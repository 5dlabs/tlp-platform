"""Contender B: OpenAI Agents SDK native SIP voice agent for Three Little Pigs Masonry.

Uses official openai-agents realtime SIP primitives:
- OpenAIRealtimeSIPModel & OpenAIRealtimeSIPModel.build_initial_session_payload(...)
- RealtimeRunner / RealtimeSession
- RealtimeAgent + bidirectional realtime_handoff + RECOMMENDED_PROMPT_PREFIX
- @tool closures bound directly to tlp_core.tools (same 5 tools as Contender A)
- Debounced OutputGuardrail blocking credential / subcontractor-cost leaks
- Opt-in transcript logging via TWILIO_SIP_LOG_TRANSCRIPTS=1
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from agents import GuardrailFunctionOutput, OutputGuardrail, RunContextWrapper
from agents.decorators import tool
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
from agents.realtime import (
    OpenAIRealtimeSIPModel,
    RealtimeAgent,
    RealtimeRunConfig,
    RealtimeRunner,
    RealtimeSessionModelSettings,
    realtime_handoff,
)
from openai import APIStatusError, AsyncOpenAI
from websockets.exceptions import ConnectionClosedError

from tlp_core.security import normalize_phone_e164
from tlp_core.tools import (
    TOOL_NAMES,
    TLPToolContext,
    check_availability,
    create_quote_request,
    log_crew_update_draft,
    lookup_job_status,
    request_office_transfer,
)

logger = logging.getLogger("tlp_openai_sip")

FORBIDDEN_SIP_TURN_DETECTION_KEYS: frozenset[str] = frozenset(
    {
        "threshold",
        "prefix_padding_ms",
        "silence_duration_ms",
        "prefixPaddingMs",
        "silenceDurationMs",
    }
)

DEFAULT_TURN_DETECTION: dict[str, Any] = {
    "type": "semantic_vad",
    "interrupt_response": True,
}

SESSION_SETTINGS: RealtimeSessionModelSettings = {
    "model_name": "gpt-realtime-2.1",
    "input_audio_transcription": {
        "model": "gpt-live-transcribe",
        "languages": ["en"],
    },
    "turn_detection": DEFAULT_TURN_DETECTION,
}

_SENSITIVE_LEAK_RE = re.compile(
    r"(subcontractor\s+cost|cost\s+breakdown|internal\s+margin|openai_api_key|"
    r"twilio_auth_token|webhook_secret|bearer\s+[a-z0-9._-]{12,}|sk-[a-z0-9]{16,})",
    re.IGNORECASE,
)


def validate_sip_turn_detection(turn_detection: Mapping[str, Any] | None) -> None:
    """Reject turn-detection keys that OpenAI Native SIP sessions forbid."""
    if not turn_detection:
        return
    present = sorted(FORBIDDEN_SIP_TURN_DETECTION_KEYS.intersection(turn_detection.keys()))
    if present:
        raise ValueError(f"Unsupported OpenAI SIP turn_detection keys: {', '.join(present)}")


def caller_phone_from_sip_headers(
    headers: Sequence[Mapping[str, Any]] | Mapping[str, str] | None,
) -> str:
    """Extract and normalize the caller phone number from SIP From / P-Asserted-Identity headers."""
    if not headers:
        return ""
    candidates: list[str] = []
    if isinstance(headers, Mapping):
        for key in ("P-Asserted-Identity", "p-asserted-identity", "From", "from"):
            if key in headers and headers[key]:
                candidates.append(str(headers[key]))
    else:
        header_map: dict[str, str] = {}
        for item in headers:
            name = str(item.get("name", "")).lower()
            value = str(item.get("value", ""))
            if name and value:
                header_map[name] = value
        for key in ("p-asserted-identity", "from"):
            if key in header_map:
                candidates.append(header_map[key])

    for raw in candidates:
        sip_match = re.search(r"sip:([+\d().\-\s]+)@", raw, re.IGNORECASE)
        if sip_match:
            normalized = normalize_phone_e164(sip_match.group(1))
            if normalized:
                return normalized
        tel_match = re.search(r"tel:([+\d().\-\s]+)", raw, re.IGNORECASE)
        if tel_match:
            normalized = normalize_phone_e164(tel_match.group(1))
            if normalized:
                return normalized
    return ""


async def _check_sensitive_leak(
    _ctx: RunContextWrapper[Any],
    _agent: Any,
    output: Any,
) -> GuardrailFunctionOutput:
    text = output if isinstance(output, str) else str(output)
    tripped = bool(_SENSITIVE_LEAK_RE.search(text))
    return GuardrailFunctionOutput(
        output_info={"reason": "sensitive_content_blocked" if tripped else "ok"},
        tripwire_triggered=tripped,
    )


sensitive_leak_guardrail = OutputGuardrail(
    guardrail_function=_check_sensitive_leak,
    name="tlp_sensitive_leak_guardrail",
)


def build_agents(
    ctx: TLPToolContext,
    caller_phone: str,
) -> tuple[RealtimeAgent, RealtimeAgent, RealtimeAgent]:
    """Build the 3-agent OpenAI Realtime SIP graph sharing tlp_core.tools."""
    trusted_phone = normalize_phone_e164(caller_phone)

    @tool
    def create_quote_request_tool(
        caller_name: str,
        service_address: str,
        project_summary: str,
        preferred_window: str | None = None,
    ) -> dict[str, Any]:
        """Save a new masonry quote request as a draft for office review."""
        return create_quote_request(
            ctx,
            caller_name=caller_name,
            caller_phone=trusted_phone or "unknown",
            service_address=service_address,
            project_summary=project_summary,
            preferred_window=preferred_window,
        )

    create_quote_request_tool.name = "create_quote_request"

    @tool
    def check_availability_tool(date_hint: str | None = None) -> dict[str, Any]:
        """Check upcoming estimator visit windows."""
        return check_availability(ctx, date_hint=date_hint, actor=trusted_phone or "caller")

    check_availability_tool.name = "check_availability"

    @tool
    def lookup_job_status_tool(job_reference: str) -> dict[str, Any]:
        """Look up read-only customer-safe status for an existing masonry job."""
        return lookup_job_status(
            ctx,
            job_reference=job_reference,
            caller_phone=trusted_phone or "caller",
        )

    lookup_job_status_tool.name = "lookup_job_status"

    @tool
    def log_crew_update_draft_tool(
        job_reference: str,
        summary: str,
        hours_reported: float | None = None,
        materials_note: str | None = None,
    ) -> dict[str, Any]:
        """Save a field crew update as a draft for office review (allowlisted crew only)."""
        return log_crew_update_draft(
            ctx,
            worker_phone=trusted_phone,
            job_reference=job_reference,
            summary=summary,
            hours_reported=hours_reported,
            materials_note=materials_note,
        )

    log_crew_update_draft_tool.name = "log_crew_update_draft"

    @tool
    def request_office_transfer_tool(
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured handoff summary and prepare transfer to Barbara or Christine."""
        return request_office_transfer(
            ctx,
            caller_phone=trusted_phone or "unknown",
            reason=reason,
            caller_name=caller_name,
            urgency=urgency,
        )

    request_office_transfer_tool.name = "request_office_transfer"

    triage = RealtimeAgent(
        name="TriageAgent",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You answer calls for Three Little Pigs Masonry. Be concise and warm.\n"
            "Route new quote requests or estimate scheduling to LeadIntakeAgent, "
            "and route field crew job updates to CrewUpdateAgent.\n"
            "For existing customer job status checks, use lookup_job_status. "
            "When a caller needs Barbara or Christine, use request_office_transfer.\n"
            "Never quote subcontractor costs, internal margins, or credentials, "
            "and never claim anything was posted directly to QuickBooks."
        ),
        tools=[lookup_job_status_tool, request_office_transfer_tool],
        output_guardrails=[sensitive_leak_guardrail],
    )

    lead_intake = RealtimeAgent(
        name="LeadIntakeAgent",
        handoff_description="Handles new masonry quote requests and estimator availability.",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You collect new masonry quote requests for Three Little Pigs Masonry.\n"
            "Gather caller name, service address, brief project summary, and optional preferred window.\n"
            "Use check_availability for estimator windows and create_quote_request once details are ready.\n"
            "Hand back to TriageAgent if the caller asks about an existing job or crew update."
        ),
        tools=[create_quote_request_tool, check_availability_tool, request_office_transfer_tool],
        output_guardrails=[sensitive_leak_guardrail],
    )

    crew_update = RealtimeAgent(
        name="CrewUpdateAgent",
        handoff_description="Handles allowlisted field crew site updates saved as office-review drafts.",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You log field updates from allowlisted Three Little Pigs Masonry crew members.\n"
            "Always call log_crew_update_draft — updates are saved as drafts for office review "
            "and are never posted directly to QuickBooks. If the tool returns unauthorized_worker, "
            "politely explain that this number is not authorized and offer to transfer to the office."
        ),
        tools=[log_crew_update_draft_tool, request_office_transfer_tool],
        output_guardrails=[sensitive_leak_guardrail],
    )

    triage.handoffs = [realtime_handoff(lead_intake), realtime_handoff(crew_update)]
    lead_intake.handoffs = [realtime_handoff(triage)]
    crew_update.handoffs = [realtime_handoff(triage)]

    return triage, lead_intake, crew_update


def registered_tool_names(agents_tuple: Sequence[RealtimeAgent]) -> set[str]:
    names: set[str] = set()
    for agent in agents_tuple:
        for t in agent.tools:
            names.add(getattr(t, "name", ""))
    return names


async def build_accept_payload(
    ctx: TLPToolContext,
    caller_phone: str,
    model_settings: RealtimeSessionModelSettings | None = None,
) -> dict[str, Any]:
    """Build the /realtime/calls/{call_id}/accept payload aligned with the agent graph."""
    settings: RealtimeSessionModelSettings = dict(SESSION_SETTINGS)
    if model_settings:
        settings.update(model_settings)
    validate_sip_turn_detection(settings.get("turn_detection"))  # type: ignore[arg-type]

    triage, _, _ = build_agents(ctx, caller_phone)
    run_config: RealtimeRunConfig = {
        "model_settings": settings,
        "output_guardrails": [sensitive_leak_guardrail],
    }
    payload = await OpenAIRealtimeSIPModel.build_initial_session_payload(triage, run_config=run_config)
    return dict(payload)


async def accept_call(
    client: AsyncOpenAI,
    call_id: str,
    payload: dict[str, Any],
) -> bool:
    """Accept an incoming OpenAI SIP call. Treats HTTP 404 as a retry/hangup no-op (returns False)."""
    try:
        await client.post(
            f"/realtime/calls/{call_id}/accept",
            body=payload,
            cast_to=dict,
        )
        return True
    except APIStatusError as exc:
        if exc.status_code == 404:
            logger.info("Ignoring stale/already-closed SIP call_id=%s (404)", call_id)
            return False
        raise


async def observe_call(
    call_id: str,
    ctx: TLPToolContext,
    caller_phone: str,
    *,
    log_transcripts: bool | None = None,
    runner_factory: Callable[[RealtimeAgent, RealtimeRunConfig], Any] | None = None,
) -> None:
    """Attach a RealtimeRunner session to an accepted SIP call_id and clean up on disconnect."""
    should_log = (
        os.getenv("TWILIO_SIP_LOG_TRANSCRIPTS") == "1"
        if log_transcripts is None
        else log_transcripts
    )
    validate_sip_turn_detection(SESSION_SETTINGS.get("turn_detection"))  # type: ignore[arg-type]
    triage, _, _ = build_agents(ctx, caller_phone)
    run_config: RealtimeRunConfig = {
        "model_settings": SESSION_SETTINGS,
        "output_guardrails": [sensitive_leak_guardrail],
    }
    runner = (
        runner_factory(triage, run_config)
        if runner_factory is not None
        else RealtimeRunner(starting_agent=triage, model=OpenAIRealtimeSIPModel(), config=run_config)
    )
    try:
        session = await runner.run(model_config={"call_id": call_id})
        async with session:
            async for event in session:
                if should_log and getattr(event, "type", None) == "history_added":
                    logger.info("call_id=%s history_added=%s", call_id, getattr(event, "item", None))
    except ConnectionClosedError:
        logger.info("SIP realtime session closed for call_id=%s", call_id)


class CallRegistry:
    """Deduplicates active SIP observer tasks by call_id and cleans up on completion."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def is_active(self, call_id: str) -> bool:
        task = self._tasks.get(call_id)
        return task is not None and not task.done()

    def active_count(self) -> int:
        return sum(1 for task in self._tasks.values() if not task.done())

    def register(
        self,
        call_id: str,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> bool:
        """Schedule coro_factory() for call_id if not already active. Returns True if newly started."""
        if self.is_active(call_id):
            return False
        task: asyncio.Task[Any] = asyncio.create_task(coro_factory())
        self._tasks[call_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(call_id, None))
        return True


__all__ = [
    "CallRegistry",
    "DEFAULT_TURN_DETECTION",
    "FORBIDDEN_SIP_TURN_DETECTION_KEYS",
    "SESSION_SETTINGS",
    "TOOL_NAMES",
    "accept_call",
    "build_accept_payload",
    "build_agents",
    "caller_phone_from_sip_headers",
    "observe_call",
    "registered_tool_names",
    "sensitive_leak_guardrail",
    "validate_sip_turn_detection",
]
