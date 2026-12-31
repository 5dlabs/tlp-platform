"""Contender B: OpenAI Agents SDK native SIP voice agent for Three Little Pigs Masonry.

Uses official openai-agents realtime SIP primitives:
- OpenAIRealtimeSIPModel & OpenAIRealtimeSIPModel.build_initial_session_payload(...)
- client.realtime.calls.{accept,refer,reject}
- RealtimeRunner / RealtimeSession
- RealtimeAgent + bidirectional realtime_handoff + RECOMMENDED_PROMPT_PREFIX
- @tool(name_override=...) closures bound directly to tlp_core.tools (same 5 tools as Contender A)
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
from openai import APIStatusError, AsyncOpenAI, NotFoundError
from websockets.exceptions import ConnectionClosedError

from tlp_core.access import Principal, resolve_principal
from tlp_core.phase4_tools import (
    check_service_area_and_scope,
    list_my_jobs_today,
    log_after_hours_callback,
    log_crew_hours_draft,
)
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
from tlp_openai_sip.guardrails import (
    SENSITIVE_LEAK_RE as _SENSITIVE_LEAK_RE,
    draft_only_tool_input_guardrail,
    scrub_sensitive_tool_output_guardrail,
    sensitive_leak_guardrail,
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

# Guardrails centralized in tlp_openai_sip.guardrails.


def validate_sip_turn_detection(turn_detection: Mapping[str, Any] | None) -> None:
    """Reject turn-detection keys that OpenAI Native SIP sessions forbid."""
    if not turn_detection:
        return
    present = sorted(FORBIDDEN_SIP_TURN_DETECTION_KEYS.intersection(turn_detection.keys()))
    if present:
        raise ValueError(f"Unsupported OpenAI SIP turn_detection keys: {', '.join(present)}")


def sip_header_value(
    headers: Sequence[Any] | Mapping[str, str] | None,
    target_name: str,
) -> str:
    """Read a SIP header value from either typed DataSipHeader objects or plain dicts."""
    if not headers or not target_name:
        return ""
    needle = target_name.lower()
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == needle and value:
                return str(value)
        return ""

    for item in headers:
        if isinstance(item, Mapping):
            name = item.get("name")
            value = item.get("value")
        else:
            name = getattr(item, "name", None)
            value = getattr(item, "value", None)
        if name is not None and str(name).lower() == needle and value:
            return str(value)
    return ""


def phone_from_sip_uri(raw: str) -> str:
    """Extract and normalize an E.164 phone number from a SIP or tel URI header value."""
    if not raw:
        return ""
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


def caller_phone_from_sip_headers(
    headers: Sequence[Any] | Mapping[str, str] | None,
) -> str:
    """Extract and normalize the caller phone number from SIP P-Asserted-Identity or From headers."""
    for header_name in ("P-Asserted-Identity", "From"):
        raw = sip_header_value(headers, header_name)
        normalized = phone_from_sip_uri(raw)
        if normalized:
            return normalized
    return ""


# sensitive_leak_guardrail is imported from tlp_openai_sip.guardrails.


def build_agents(
    ctx: TLPToolContext,
    caller_phone: str,
    *,
    call_id: str | None = None,
    openai_client: AsyncOpenAI | None = None,
    crew_line: bool = False,
) -> tuple[RealtimeAgent, RealtimeAgent, RealtimeAgent]:
    """Build the 3-agent OpenAI Realtime SIP graph sharing tlp_core.tools."""
    del crew_line  # Used by starting_agent(); graph topology depends on allowlist status.
    trusted_phone = normalize_phone_e164(caller_phone)
    resolved = resolve_principal(ctx.store, caller_phone)
    principal = resolved if resolved is not None else Principal(trusted_phone, "customer")
    is_worker = ctx.store.get_active_worker(trusted_phone) is not None

    @tool(
        name_override="create_quote_request",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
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

    @tool(
        name_override="check_availability",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def check_availability_tool(date_hint: str | None = None) -> dict[str, Any]:
        """Check upcoming estimator visit windows."""
        return check_availability(ctx, date_hint=date_hint, actor=trusted_phone or "caller")

    @tool(
        name_override="lookup_job_status",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def lookup_job_status_tool(job_reference: str) -> dict[str, Any]:
        """Look up read-only customer-safe status for an existing masonry job."""
        return lookup_job_status(
            ctx,
            job_reference=job_reference,
            caller_phone=trusted_phone or "caller",
        )

    @tool(
        name_override="log_crew_update_draft",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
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

    @tool(
        name_override="request_office_transfer",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    async def request_office_transfer_tool(
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured handoff summary and transfer the caller to Barbara or Christine."""
        result = request_office_transfer(
            ctx,
            caller_phone=trusted_phone or "unknown",
            reason=reason,
            caller_name=caller_name,
            urgency=urgency,
        )
        if call_id and openai_client is not None:
            try:
                await openai_client.realtime.calls.refer(call_id, target_uri=result["target_uri"])
                result["sip_transferred"] = True
            except Exception as exc:
                logger.warning("OpenAI SIP refer failed for call_id=%s: %s", call_id, exc)
                result["sip_transferred"] = False
                result["transfer_error"] = "transfer_failed"
        else:
            result["sip_transferred"] = False
        return result

    @tool(
        name_override="check_service_area_and_scope",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def check_service_area_and_scope_tool(
        postal_code: str,
        work_description: str,
    ) -> dict[str, Any]:
        """Verify GTA postal prefix and masonry work type before booking an estimator visit."""
        return check_service_area_and_scope(postal_code=postal_code, work_description=work_description)

    @tool(
        name_override="log_after_hours_callback",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def log_after_hours_callback_tool(
        caller_name: str,
        reason: str,
    ) -> dict[str, Any]:
        """Save an after-hours callback task for morning office review."""
        return log_after_hours_callback(
            ctx,
            principal=principal,
            caller_name=caller_name,
            reason=reason,
        )

    @tool(
        name_override="list_my_jobs_today",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def list_my_jobs_today_tool() -> dict[str, Any]:
        """Return today's assigned jobs for the allowlisted crew caller."""
        return list_my_jobs_today(ctx, principal=principal)

    @tool(
        name_override="log_crew_hours_draft",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def log_crew_hours_draft_tool(
        job_reference: str,
        hours_reported: float,
        summary: str,
    ) -> dict[str, Any]:
        """Log daily crew hours as an office-review draft with Toronto-date conflict detection."""
        return log_crew_hours_draft(
            ctx,
            principal=principal,
            job_reference=job_reference,
            hours_reported=hours_reported,
            summary=summary,
        )

    triage = RealtimeAgent(
        name="TriageAgent",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You answer calls for Three Little Pigs Masonry. Be concise and warm.\n"
            "Route new quote requests or estimate scheduling to LeadIntakeAgent.\n"
            "For existing customer job status checks, use lookup_job_status. "
            "Use check_service_area_and_scope to verify GTA service area and masonry scope. "
            "If the office is closed or the caller wants a callback, use log_after_hours_callback. "
            "When a caller needs Barbara or Christine, use request_office_transfer.\n"
            "Never quote subcontractor costs, internal margins, or credentials, "
            "and never claim anything was posted directly to QuickBooks."
        ),
        tools=[
            lookup_job_status_tool,
            check_service_area_and_scope_tool,
            log_after_hours_callback_tool,
            request_office_transfer_tool,
        ],
        output_guardrails=[sensitive_leak_guardrail],
    )

    lead_intake = RealtimeAgent(
        name="LeadIntakeAgent",
        handoff_description="Handles new masonry quote requests and estimator availability.",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You collect new masonry quote requests for Three Little Pigs Masonry.\n"
            "Gather caller name, service address, brief project summary, and optional preferred window.\n"
            "Use check_service_area_and_scope to confirm GTA service area and masonry scope, "
            "check_availability for estimator windows, and create_quote_request once details are ready. "
            "If the office is closed or the caller wants a callback, use log_after_hours_callback.\n"
            "Hand back to TriageAgent if the caller asks about an existing job."
        ),
        tools=[
            create_quote_request_tool,
            check_availability_tool,
            check_service_area_and_scope_tool,
            log_after_hours_callback_tool,
            request_office_transfer_tool,
        ],
        output_guardrails=[sensitive_leak_guardrail],
    )

    crew_update = RealtimeAgent(
        name="CrewUpdateAgent",
        handoff_description="Handles allowlisted field crew site updates saved as office-review drafts.",
        instructions=(
            f"{RECOMMENDED_PROMPT_PREFIX}\n"
            "You log field updates from allowlisted Three Little Pigs Masonry crew members.\n"
            "Always call log_crew_update_draft — updates are saved as drafts for office review "
            "and are never posted directly to QuickBooks. "
            "Use list_my_jobs_today to check today's assigned jobs and log_crew_hours_draft to submit daily hours drafts. "
            "If the tool returns unauthorized_worker, "
            "politely explain that this number is not authorized and offer to transfer to the office."
        ),
        tools=[
            log_crew_update_draft_tool,
            list_my_jobs_today_tool,
            log_crew_hours_draft_tool,
            request_office_transfer_tool,
        ],
        output_guardrails=[sensitive_leak_guardrail],
    )

    triage_handoffs = [realtime_handoff(lead_intake)]
    if is_worker:
        triage_handoffs.append(realtime_handoff(crew_update))
    triage.handoffs = triage_handoffs
    lead_intake.handoffs = [realtime_handoff(triage)]
    crew_update.handoffs = [realtime_handoff(triage)]

    return triage, lead_intake, crew_update


def starting_agent(
    ctx: TLPToolContext,
    caller_phone: str,
    *,
    call_id: str | None = None,
    openai_client: AsyncOpenAI | None = None,
    crew_line: bool = False,
) -> RealtimeAgent:
    """Return CrewUpdateAgent directly for allowlisted workers on the crew line; else TriageAgent."""
    triage, _, crew_update = build_agents(
        ctx,
        caller_phone,
        call_id=call_id,
        openai_client=openai_client,
        crew_line=crew_line,
    )
    if crew_line and ctx.store.get_active_worker(normalize_phone_e164(caller_phone)) is not None:
        return crew_update
    return triage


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
    *,
    call_id: str | None = None,
    openai_client: AsyncOpenAI | None = None,
    crew_line: bool = False,
) -> dict[str, Any]:
    """Build the /realtime/calls/{call_id}/accept payload aligned with the agent graph."""
    settings: RealtimeSessionModelSettings = dict(SESSION_SETTINGS)
    if model_settings:
        settings.update(model_settings)
    validate_sip_turn_detection(settings.get("turn_detection"))  # type: ignore[arg-type]

    entry = starting_agent(
        ctx,
        caller_phone,
        call_id=call_id,
        openai_client=openai_client,
        crew_line=crew_line,
    )
    run_config: RealtimeRunConfig = {
        "model_settings": settings,
    }
    payload = await OpenAIRealtimeSIPModel.build_initial_session_payload(entry, run_config=run_config)
    dumped = payload.model_dump(exclude_none=True, mode="json")
    dumped.setdefault("type", "realtime")
    return dumped


async def accept_call(
    client: AsyncOpenAI,
    call_id: str,
    payload: dict[str, Any],
) -> bool:
    """Accept an incoming OpenAI SIP call via client.realtime.calls.accept. Treats 404 as no-op."""
    try:
        await client.realtime.calls.accept(call_id, **payload)
        return True
    except NotFoundError:
        logger.info("Ignoring stale/already-closed SIP call_id=%s (404)", call_id)
        return False
    except APIStatusError as exc:
        if exc.status_code == 404:
            logger.info("Ignoring stale/already-closed SIP call_id=%s (404)", call_id)
            return False
        raise


async def reject_call(
    client: AsyncOpenAI,
    call_id: str,
    status_code: int = 603,
) -> bool:
    """Reject an incoming OpenAI SIP call at the SIP edge before consuming realtime audio."""
    try:
        await client.realtime.calls.reject(call_id, status_code=status_code)
        return True
    except NotFoundError:
        logger.info("Ignoring stale/already-closed SIP call_id=%s on reject (404)", call_id)
        return False
    except APIStatusError as exc:
        if exc.status_code == 404:
            logger.info("Ignoring stale/already-closed SIP call_id=%s on reject (404)", call_id)
            return False
        raise


async def hangup_call(client: AsyncOpenAI, call_id: str) -> bool:
    """End an active OpenAI SIP call via client.realtime.calls.hangup. Treats 404 as no-op."""
    try:
        await client.realtime.calls.hangup(call_id)
        return True
    except NotFoundError:
        logger.info("Ignoring stale/already-closed SIP call_id=%s on hangup (404)", call_id)
        return False
    except APIStatusError as exc:
        if exc.status_code == 404:
            logger.info("Ignoring stale/already-closed SIP call_id=%s on hangup (404)", call_id)
            return False
        raise


async def create_webrtc_call(
    client: AsyncOpenAI,
    *,
    sdp: str,
    session_payload: dict[str, Any] | None = None,
) -> Any:
    """Create a Realtime API WebRTC call via ``client.realtime.calls.create`` (returns SDP answer bytes).

    Note: this endpoint handles WebRTC SDP setup, not outbound PSTN/SIP trunk dialing.
    """
    if session_payload is not None:
        return await client.realtime.calls.create(sdp=sdp, session=session_payload)  # type: ignore[arg-type]
    return await client.realtime.calls.create(sdp=sdp)


async def observe_call(
    call_id: str,
    ctx: TLPToolContext,
    caller_phone: str,
    *,
    crew_line: bool = False,
    openai_client: AsyncOpenAI | None = None,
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
    entry = starting_agent(
        ctx,
        caller_phone,
        call_id=call_id,
        openai_client=openai_client,
        crew_line=crew_line,
    )
    run_config: RealtimeRunConfig = {
        "model_settings": SESSION_SETTINGS,
    }
    runner = (
        runner_factory(entry, run_config)
        if runner_factory is not None
        else RealtimeRunner(starting_agent=entry, model=OpenAIRealtimeSIPModel(), config=run_config)
    )
    try:
        session = await runner.run(model_config={"call_id": call_id})
        async with session:
            async for event in session:
                if should_log and getattr(event, "type", None) == "history_added":
                    logger.info("call_id=%s history_added=%s", call_id, getattr(event, "item", None))
    except ConnectionClosedError:
        logger.info("SIP realtime session closed abnormally for call_id=%s", call_id)
    except Exception:
        logger.exception("SIP realtime observer failed for call_id=%s", call_id)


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
    "create_webrtc_call",
    "hangup_call",
    "observe_call",
    "phone_from_sip_uri",
    "registered_tool_names",
    "reject_call",
    "sensitive_leak_guardrail",
    "sip_header_value",
    "starting_agent",
    "validate_sip_turn_detection",
]
