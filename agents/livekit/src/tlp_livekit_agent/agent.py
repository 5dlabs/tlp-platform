"""Contender A: LiveKit Agents (Python) multi-agent voice worker for Three Little Pigs Masonry.

Mirrors Contender B's 3-agent handoff graph (TriageAgent -> LeadIntakeAgent / CrewUpdateAgent)
and imports the exact same 5 application-owned tools from tlp_core.tools.
Defaults to LiveKit Inference so STT/LLM/TTS require only LiveKit Cloud credentials.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

from livekit import api
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolError,
    function_tool,
)
from livekit.protocol import sip as proto_sip

from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store
from tlp_core.tools import (
    TOOL_NAMES,
    TLPToolContext,
    check_availability as core_check_availability,
    create_quote_request as core_create_quote_request,
    log_crew_update_draft as core_log_crew_update_draft,
    lookup_job_status as core_lookup_job_status,
    request_office_transfer as core_request_office_transfer,
)

logger = logging.getLogger("tlp_livekit_agent")

# Default LiveKit Inference model descriptors (overridable via env vars).
# UNVERIFIED: Confirm active LiveKit Inference model availability against live project via `lk docs`.
DEFAULT_STT_MODEL = "deepgram/nova-3"
DEFAULT_LLM_MODEL = "openai/gpt-4.1-mini"
DEFAULT_TTS_MODEL = "cartesia/sonic-3"


@dataclass
class TLPLiveKitUserData:
    """Authoritative per-session state kept separate from model-supplied arguments."""

    tool_ctx: TLPToolContext
    caller_phone: str = ""
    room_name: str = ""
    sip_participant_identity: str = ""
    livekit_api: Any | None = None


TLPRunContext = RunContext[TLPLiveKitUserData]


async def transfer_sip_caller(userdata: TLPLiveKitUserData, transfer_to: str) -> bool:
    """Execute a SIP REFER cold transfer via TransferSIPParticipant when in a live SIP room."""
    if not (userdata.livekit_api and userdata.room_name and userdata.sip_participant_identity):
        return False
    req = proto_sip.TransferSIPParticipantRequest(
        room_name=userdata.room_name,
        participant_identity=userdata.sip_participant_identity,
        transfer_to=transfer_to,
        play_dialtone=True,
    )
    await userdata.livekit_api.sip.transfer_sip_participant(req)
    return True


async def _run_office_transfer(
    context: TLPRunContext,
    reason: str,
    caller_name: str | None = None,
    urgency: Literal["normal", "urgent"] = "normal",
) -> dict[str, Any]:
    userdata = context.userdata
    result = core_request_office_transfer(
        userdata.tool_ctx,
        caller_phone=userdata.caller_phone or "unknown",
        reason=reason,
        caller_name=caller_name,
        urgency=urgency,
    )
    try:
        transferred = await transfer_sip_caller(userdata, result["target_uri"])
    except Exception as exc:
        logger.warning("SIP transfer failed: %s", exc)
        raise ToolError("Unable to complete live phone transfer right now; summary was logged for the office.") from exc
    result["sip_transferred"] = transferred
    return result


class TriageAgent(Agent):
    """Entry agent greeting callers and routing to lead intake or crew updates."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You answer phone calls for Three Little Pigs Masonry. Be concise and warm. "
                "Route new masonry quote requests or estimate scheduling to LeadIntakeAgent, "
                "and route field crew job updates to CrewUpdateAgent. "
                "For existing customer job status checks, use lookup_job_status. "
                "When a caller needs Barbara or Christine, use request_office_transfer. "
                "Never quote subcontractor costs, internal margins, or credentials, "
                "and never claim anything was posted directly to QuickBooks."
            )
        )

    @function_tool
    async def lookup_job_status(self, context: TLPRunContext, job_reference: str) -> dict[str, Any]:
        """Look up read-only customer-safe status for an existing masonry job."""
        userdata = context.userdata
        try:
            return core_lookup_job_status(
                userdata.tool_ctx,
                job_reference=job_reference,
                caller_phone=userdata.caller_phone or "caller",
            )
        except Exception as exc:
            raise ToolError("Job status lookup is temporarily unavailable; please offer a callback.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(context, reason=reason, caller_name=caller_name, urgency=urgency)

    @function_tool
    async def handoff_to_lead_intake(self, context: TLPRunContext) -> Agent:
        """Transfer conversation control to LeadIntakeAgent for new quote requests or estimator availability."""
        del context
        return LeadIntakeAgent()

    @function_tool
    async def handoff_to_crew_update(self, context: TLPRunContext) -> Agent:
        """Transfer conversation control to CrewUpdateAgent for field crew job updates."""
        del context
        return CrewUpdateAgent()


class LeadIntakeAgent(Agent):
    """Focused specialist for new masonry quote requests and estimator availability."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You collect new masonry quote requests for Three Little Pigs Masonry. "
                "Gather caller name, service address, brief project summary, and optional preferred window. "
                "Use check_availability for estimator windows and create_quote_request once details are ready. "
                "Call return_to_triage if the caller asks about an existing job or crew update."
            )
        )

    @function_tool
    async def create_quote_request(
        self,
        context: TLPRunContext,
        caller_name: str,
        service_address: str,
        project_summary: str,
        preferred_window: str | None = None,
    ) -> dict[str, Any]:
        """Save a new masonry quote request as a draft for office review."""
        userdata = context.userdata
        try:
            return core_create_quote_request(
                userdata.tool_ctx,
                caller_name=caller_name,
                caller_phone=userdata.caller_phone or "unknown",
                service_address=service_address,
                project_summary=project_summary,
                preferred_window=preferred_window,
            )
        except Exception as exc:
            raise ToolError("Could not save the quote request right now; please offer to transfer to the office.") from exc

    @function_tool
    async def check_availability(
        self,
        context: TLPRunContext,
        date_hint: str | None = None,
    ) -> dict[str, Any]:
        """Check upcoming estimator visit windows."""
        userdata = context.userdata
        try:
            return core_check_availability(
                userdata.tool_ctx,
                date_hint=date_hint,
                actor=userdata.caller_phone or "caller",
            )
        except Exception as exc:
            raise ToolError("Estimator calendar is temporarily unavailable.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(context, reason=reason, caller_name=caller_name, urgency=urgency)

    @function_tool
    async def return_to_triage(self, context: TLPRunContext) -> Agent:
        """Return conversation control to TriageAgent."""
        del context
        return TriageAgent()


class CrewUpdateAgent(Agent):
    """Focused specialist for allowlisted field crew updates saved as office-review drafts."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You log field updates from allowlisted Three Little Pigs Masonry crew members. "
                "Always call log_crew_update_draft — updates are saved as drafts for office review "
                "and never posted directly to QuickBooks. If the tool returns unauthorized_worker, "
                "politely explain that this number is not authorized and offer to transfer to the office."
            )
        )

    @function_tool
    async def log_crew_update_draft(
        self,
        context: TLPRunContext,
        job_reference: str,
        summary: str,
        hours_reported: float | None = None,
        materials_note: str | None = None,
    ) -> dict[str, Any]:
        """Save a field crew update as a draft for office review (allowlisted crew only)."""
        userdata = context.userdata
        try:
            return core_log_crew_update_draft(
                userdata.tool_ctx,
                worker_phone=userdata.caller_phone,
                job_reference=job_reference,
                summary=summary,
                hours_reported=hours_reported,
                materials_note=materials_note,
            )
        except Exception as exc:
            raise ToolError("Could not save the crew draft right now.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(context, reason=reason, caller_name=caller_name, urgency=urgency)

    @function_tool
    async def return_to_triage(self, context: TLPRunContext) -> Agent:
        """Return conversation control to TriageAgent."""
        del context
        return TriageAgent()


def registered_domain_tool_names() -> set[str]:
    """Return the domain tool names registered across the 3 LiveKit agents (excluding handoffs)."""
    agents = (TriageAgent(), LeadIntakeAgent(), CrewUpdateAgent())
    names: set[str] = set()
    for agent in agents:
        for tool in agent.tools:
            info = getattr(tool, "info", None)
            name = getattr(info, "name", None) or getattr(tool, "name", "")
            if name in TOOL_NAMES:
                names.add(name)
    return names


def create_server(tool_ctx: TLPToolContext | None = None) -> AgentServer:
    """Create the LiveKit AgentServer using LiveKit Inference defaults."""
    server = AgentServer()

    @server.rtc_session(agent_name="tlp-livekit-agent")
    async def entrypoint(ctx: JobContext) -> None:
        await ctx.connect()
        active_tool_ctx = tool_ctx or TLPToolContext(
            store=Store(os.getenv("TLP_DB_PATH", ":memory:")),
            office_transfer_target=os.getenv("TLP_OFFICE_TRANSFER_URI", "tel:+10000000000"),
        )
        participant = await ctx.wait_for_participant()
        raw_phone = (participant.attributes or {}).get("sip.phoneNumber", "")
        caller_phone = normalize_phone_e164(raw_phone)

        livekit_api = api.LiveKitAPI()
        userdata = TLPLiveKitUserData(
            tool_ctx=active_tool_ctx,
            caller_phone=caller_phone,
            room_name=ctx.room.name,
            sip_participant_identity=participant.identity,
            livekit_api=livekit_api,
        )
        session: AgentSession[TLPLiveKitUserData] = AgentSession(
            stt=os.getenv("LIVEKIT_STT_MODEL", DEFAULT_STT_MODEL),
            llm=os.getenv("LIVEKIT_LLM_MODEL", DEFAULT_LLM_MODEL),
            tts=os.getenv("LIVEKIT_TTS_MODEL", DEFAULT_TTS_MODEL),
            userdata=userdata,
        )
        try:
            await session.start(agent=TriageAgent(), room=ctx.room)
        finally:
            await livekit_api.aclose()

    return server


__all__ = [
    "CrewUpdateAgent",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_STT_MODEL",
    "DEFAULT_TTS_MODEL",
    "LeadIntakeAgent",
    "TLPLiveKitUserData",
    "TriageAgent",
    "create_server",
    "registered_domain_tool_names",
    "transfer_sip_caller",
]
