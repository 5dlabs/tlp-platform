"""Contender A: LiveKit Agents (Python) multi-agent voice worker for Three Little Pigs Masonry.

Mirrors Contender B's 3-agent handoff graph (TriageAgent -> LeadIntakeAgent / CrewUpdateAgent)
and imports the exact same 5 application-owned tools from tlp_core.tools.
Defaults to LiveKit Inference so STT/LLM/TTS require only LiveKit Cloud credentials,
and supports multi-model profiles (pipeline, openai_realtime, gemini_live), TaskGroup
guided intake, warm-then-cold SIP transfer, background audio, session recording,
IVR detection, LemonSlice Inference avatars (non-SIP only), and pre-dispatch live video.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    NotGivenOr,
    RunContext,
    ToolError,
    function_tool,
    llm,
    room_io,
)
from livekit.agents.voice.agent_session import VoiceActivityVideoSampler
from livekit.plugins import noise_cancellation
from livekit.protocol import sip as proto_sip

from tlp_core.access import Principal, resolve_principal
from tlp_core.ops_tools import (
    address_get_dossier as core_address_get_dossier,
    warranty_list_and_log_deficiency as core_warranty_list_and_log_deficiency,
)
from tlp_core.phase4_tools import (
    check_service_area_and_scope as core_check_service_area_and_scope,
    generate_daily_brief as core_generate_daily_brief,
    list_my_jobs_today as core_list_my_jobs_today,
    log_after_hours_callback as core_log_after_hours_callback,
    log_crew_hours_draft as core_log_crew_hours_draft,
)
from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import (
    TOOL_NAMES,
    TLPToolContext,
    check_availability as core_check_availability,
    create_quote_request as core_create_quote_request,
    log_crew_update_draft as core_log_crew_update_draft,
    lookup_job_status as core_lookup_job_status,
    request_office_transfer as core_request_office_transfer,
)
from tlp_livekit_agent.avatar import build_avatar_session, is_sip_participant
from tlp_livekit_agent.intake import build_lead_intake_task_group, persist_intake_results
from tlp_livekit_agent.models_config import (
    DEFAULT_LLM_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    build_session_kwargs,
)
from tlp_livekit_agent.telephony import (
    build_background_audio,
    build_recording_options,
    build_warm_transfer_task,
    is_ivr_detection_enabled,
)

logger = logging.getLogger("tlp_livekit_agent")


@dataclass
class TLPLiveKitUserData:
    """Authoritative per-session state kept separate from model-supplied arguments."""

    tool_ctx: TLPToolContext
    caller_phone: str = ""
    room_name: str = ""
    sip_participant_identity: str = ""
    livekit_api: Any | None = None


def _session_principal(userdata: TLPLiveKitUserData) -> Principal:
    resolved = resolve_principal(userdata.tool_ctx.store, userdata.caller_phone)
    if resolved is not None:
        return resolved
    return Principal(normalize_phone_e164(userdata.caller_phone), "customer")


TLPRunContext = RunContext[TLPLiveKitUserData]


async def transfer_sip_caller(userdata: TLPLiveKitUserData, transfer_to: str) -> bool:
    """Execute a SIP REFER cold transfer via TransferSIPParticipant and verify response status."""
    if not (userdata.livekit_api and userdata.room_name and userdata.sip_participant_identity):
        return False
    req = proto_sip.TransferSIPParticipantRequest(
        room_name=userdata.room_name,
        participant_identity=userdata.sip_participant_identity,
        transfer_to=transfer_to,
        play_dialtone=True,
    )
    resp = await userdata.livekit_api.sip.transfer_sip_participant(req)
    status = getattr(resp, "status", None)
    if status != proto_sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL:
        raise ToolError(
            "Unable to complete live phone transfer right now; summary was logged for the office."
        )
    return True


async def _run_office_transfer(
    context: TLPRunContext,
    reason: str,
    caller_name: str | None = None,
    urgency: Literal["normal", "urgent"] = "normal",
    chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
) -> dict[str, Any]:
    userdata = context.userdata
    result = core_request_office_transfer(
        userdata.tool_ctx,
        caller_phone=userdata.caller_phone or "unknown",
        reason=reason,
        caller_name=caller_name,
        urgency=urgency,
    )

    warm_task = build_warm_transfer_task(
        transfer_to=result["target_uri"],
        reason=reason,
        caller_name=caller_name,
        chat_ctx=chat_ctx,
    )
    if warm_task is not None:
        try:
            warm_result = await warm_task
            # Silence AI audio IO so it does not talk over the bridged human handoff.
            session = getattr(context, "session", None)
            if session is not None:
                try:
                    session.output.set_audio_enabled(False)
                    session.input.set_audio_enabled(False)
                except Exception as io_exc:
                    logger.debug("Could not disable session IO after warm transfer: %s", io_exc)
            result["transfer_mode"] = "warm"
            result["sip_transferred"] = True
            result["human_agent_identity"] = getattr(warm_result, "human_agent_identity", "")
            return result
        except Exception as exc:
            logger.warning("Warm transfer failed, falling back to cold SIP transfer: %s", exc)

    try:
        transferred = await transfer_sip_caller(userdata, result["target_uri"])
    except ToolError:
        raise
    except Exception as exc:
        logger.warning("SIP transfer failed: %s", exc)
        raise ToolError(
            "Unable to complete live phone transfer right now; summary was logged for the office."
        ) from exc
    result["transfer_mode"] = "cold"
    result["sip_transferred"] = transferred
    return result


class TriageAgent(Agent):
    """Entry agent greeting callers and routing to lead intake or crew updates."""

    def __init__(
        self,
        *,
        chat_ctx: NotGivenOr[llm.ChatContext | None] = NOT_GIVEN,
        allow_crew_handoff: bool = True,
    ) -> None:
        super().__init__(
            instructions=(
                "You answer phone calls and web/mobile video sessions for Three Little Pigs Masonry. "
                "Be concise and warm. "
                "Route new masonry quote requests or estimate scheduling to LeadIntakeAgent, "
                "and route field crew job updates to CrewUpdateAgent. "
                "For existing customer job status checks, use lookup_job_status. "
                "Use check_service_area_and_scope to verify GTA service area and masonry scope. "
                "If the office is closed or the caller wants a callback, use log_after_hours_callback. "
                "When a caller needs Barbara or Christine, use request_office_transfer. "
                "When a web or mobile caller shares live video of masonry damage (such as a chimney, "
                "parging, retaining wall, or brick steps), briefly describe what you observe and "
                "capture those details for the pre-dispatch estimate. "
                "Never quote subcontractor costs, internal margins, or credentials, "
                "and never claim anything was posted directly to QuickBooks."
            ),
            chat_ctx=chat_ctx,
        )
        if not allow_crew_handoff:
            self._tools = [
                t
                for t in self._tools
                if getattr(getattr(t, "info", None), "name", getattr(t, "name", ""))
                != "handoff_to_crew_update"
            ]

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
    async def check_service_area_and_scope(
        self,
        context: TLPRunContext,
        postal_code: str,
        work_description: str,
    ) -> dict[str, Any]:
        """Verify GTA postal prefix and masonry work type before booking an estimator visit."""
        del context
        try:
            return core_check_service_area_and_scope(
                postal_code=postal_code,
                work_description=work_description,
            )
        except Exception as exc:
            raise ToolError("Service area check is temporarily unavailable.") from exc

    @function_tool
    async def log_after_hours_callback(
        self,
        context: TLPRunContext,
        caller_name: str,
        reason: str,
    ) -> dict[str, Any]:
        """Save an after-hours callback task for morning office review."""
        userdata = context.userdata
        try:
            return core_log_after_hours_callback(
                userdata.tool_ctx,
                principal=_session_principal(userdata),
                caller_name=caller_name,
                reason=reason,
            )
        except Exception as exc:
            raise ToolError("Could not save the callback request right now.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(
            context,
            reason=reason,
            caller_name=caller_name,
            urgency=urgency,
            chat_ctx=self.chat_ctx,
        )

    @function_tool
    async def handoff_to_lead_intake(self, context: TLPRunContext) -> Agent:
        """Transfer conversation control to LeadIntakeAgent for new quote requests or estimator availability."""
        del context
        return LeadIntakeAgent(chat_ctx=self.chat_ctx)

    @function_tool
    async def handoff_to_crew_update(self, context: TLPRunContext) -> Agent:
        """Transfer conversation control to CrewUpdateAgent for allowlisted field crew updates."""
        userdata = context.userdata
        if userdata.tool_ctx.store.get_active_worker(userdata.caller_phone) is None:
            raise ToolError("This phone number is not authorized for crew updates.")
        return CrewUpdateAgent(chat_ctx=self.chat_ctx)


class LeadIntakeAgent(Agent):
    """Focused specialist for new masonry quote requests and estimator availability."""

    def __init__(self, *, chat_ctx: NotGivenOr[llm.ChatContext | None] = NOT_GIVEN) -> None:
        super().__init__(
            instructions=(
                "You collect new masonry quote requests for Three Little Pigs Masonry. "
                "Gather caller name, service address, brief project summary, and optional preferred window. "
                "Use check_service_area_and_scope to confirm GTA service area and masonry scope, "
                "check_availability for estimator windows, create_quote_request when all details are "
                "already known, or start_guided_intake to step through name, address confirmation, and "
                "callback number. If the office is closed or the caller wants a callback, use log_after_hours_callback. "
                "Call return_to_triage if the caller asks about an existing job or crew update."
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        self.session.generate_reply()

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
            raise ToolError(
                "Could not save the quote request right now; please offer to transfer to the office."
            ) from exc

    @function_tool
    async def start_guided_intake(
        self,
        context: TLPRunContext,
        project_summary: str,
        preferred_window: str | None = None,
        include_email: bool = False,
    ) -> dict[str, Any]:
        """Run the structured LiveKit TaskGroup workflow to collect name, address, phone, and optional email."""
        userdata = context.userdata
        try:
            session_obj = getattr(context, "session", None)
            can_summarize = isinstance(getattr(session_obj, "llm", None), llm.LLM)
            task_group = build_lead_intake_task_group(
                chat_ctx=self.chat_ctx,
                include_email=include_email,
                summarize_chat_ctx=can_summarize,
            )
            group_result = await task_group
            return persist_intake_results(
                userdata.tool_ctx,
                group_result.task_results,
                project_summary=project_summary,
                preferred_window=preferred_window,
                fallback_phone=userdata.caller_phone or "unknown",
            )
        except Exception as exc:
            raise ToolError(
                "Could not complete guided intake right now; please gather details directly or transfer to the office."
            ) from exc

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
    async def check_service_area_and_scope(
        self,
        context: TLPRunContext,
        postal_code: str,
        work_description: str,
    ) -> dict[str, Any]:
        """Verify GTA postal prefix and masonry work type before booking an estimator visit."""
        del context
        try:
            return core_check_service_area_and_scope(
                postal_code=postal_code,
                work_description=work_description,
            )
        except Exception as exc:
            raise ToolError("Service area check is temporarily unavailable.") from exc

    @function_tool
    async def log_after_hours_callback(
        self,
        context: TLPRunContext,
        caller_name: str,
        reason: str,
    ) -> dict[str, Any]:
        """Save an after-hours callback task for morning office review."""
        userdata = context.userdata
        try:
            return core_log_after_hours_callback(
                userdata.tool_ctx,
                principal=_session_principal(userdata),
                caller_name=caller_name,
                reason=reason,
            )
        except Exception as exc:
            raise ToolError("Could not save the callback request right now.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(
            context,
            reason=reason,
            caller_name=caller_name,
            urgency=urgency,
            chat_ctx=self.chat_ctx,
        )

    @function_tool
    async def return_to_triage(self, context: TLPRunContext) -> Agent:
        """Return conversation control to TriageAgent."""
        userdata = context.userdata
        allow_crew = userdata.tool_ctx.store.get_active_worker(userdata.caller_phone) is not None
        return TriageAgent(chat_ctx=self.chat_ctx, allow_crew_handoff=allow_crew)


class CrewUpdateAgent(Agent):
    """Focused specialist for allowlisted field crew updates saved as office-review drafts."""

    def __init__(self, *, chat_ctx: NotGivenOr[llm.ChatContext | None] = NOT_GIVEN) -> None:
        super().__init__(
            instructions=(
                "You log field updates from allowlisted Three Little Pigs Masonry crew members. "
                "Always call log_crew_update_draft — updates are saved as drafts for office review "
                "and never posted directly to QuickBooks. "
                "Use list_my_jobs_today to check today's assigned jobs and log_crew_hours_draft to submit daily hours drafts. "
                "If the tool returns unauthorized_worker, "
                "politely explain that this number is not authorized and offer to transfer to the office."
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        self.session.generate_reply()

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
    async def list_my_jobs_today(self, context: TLPRunContext) -> dict[str, Any]:
        """Return today's assigned jobs for the allowlisted crew caller."""
        userdata = context.userdata
        try:
            return core_list_my_jobs_today(
                userdata.tool_ctx,
                principal=_session_principal(userdata),
            )
        except Exception as exc:
            raise ToolError("Could not load today's crew schedule right now.") from exc

    @function_tool
    async def log_crew_hours_draft(
        self,
        context: TLPRunContext,
        job_reference: str,
        hours_reported: float,
        summary: str,
    ) -> dict[str, Any]:
        """Log daily crew hours as an office-review draft with Toronto-date conflict detection."""
        userdata = context.userdata
        try:
            return core_log_crew_hours_draft(
                userdata.tool_ctx,
                principal=_session_principal(userdata),
                job_reference=job_reference,
                hours_reported=hours_reported,
                summary=summary,
            )
        except Exception as exc:
            raise ToolError("Could not save the crew hours draft right now.") from exc

    @function_tool
    async def request_office_transfer(
        self,
        context: TLPRunContext,
        reason: str,
        caller_name: str | None = None,
        urgency: Literal["normal", "urgent"] = "normal",
    ) -> dict[str, Any]:
        """Log a structured summary and transfer the caller to Barbara or Christine."""
        return await _run_office_transfer(
            context,
            reason=reason,
            caller_name=caller_name,
            urgency=urgency,
            chat_ctx=self.chat_ctx,
        )

    @function_tool
    async def return_to_triage(self, context: TLPRunContext) -> Agent:
        """Return conversation control to TriageAgent."""
        userdata = context.userdata
        allow_crew = userdata.tool_ctx.store.get_active_worker(userdata.caller_phone) is not None
        return TriageAgent(chat_ctx=self.chat_ctx, allow_crew_handoff=allow_crew)


_OFFICE_VOICE_ROLES: frozenset[str] = frozenset({"office", "owner", "admin"})
_OFFICE_FORBIDDEN_MESSAGE = (
    "I'm sorry, office and executive status tools are only available to authorized "
    "Three Little Pigs Masonry office and management staff."
)


def _require_office_voice_principal(
    userdata: TLPLiveKitUserData,
    tool_name: str,
) -> tuple[Principal, dict[str, Any] | None]:
    principal = _session_principal(userdata)
    if principal.role not in _OFFICE_VOICE_ROLES:
        userdata.tool_ctx.store.append_audit(
            actor=principal.phone_e164 or principal.role,
            action=f"livekit.office_tool.{tool_name}.denied",
            target_id=userdata.room_name or None,
            details={"role": principal.role},
        )
        return principal, {
            "ok": False,
            "error": "forbidden",
            "message": _OFFICE_FORBIDDEN_MESSAGE,
        }
    return principal, None


class OfficeAssistantAgent(Agent):
    """Read-only executive & office voice assistant for David and Barbara (office/owner/admin only)."""

    def __init__(self, *, chat_ctx: NotGivenOr[llm.ChatContext | None] = NOT_GIVEN) -> None:
        super().__init__(
            instructions=(
                "You are the read-only executive and office voice assistant for Three Little Pigs Masonry, "
                "serving David, Barbara, and authorized office management. "
                "Use address_get_dossier to summarize chronological history for a property address, "
                "warranty_list_and_log_deficiency (read-only list mode) to report open warranty deficiencies "
                "and total deficiency cost, and generate_daily_brief for a role-scoped daily operational brief. "
                "Never modify records, never post to QuickBooks, and if a caller is not authorized, "
                "politely explain that office status tools are restricted to management."
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        self.session.generate_reply()

    @function_tool
    async def address_get_dossier(
        self,
        context: TLPRunContext,
        service_address: str,
    ) -> dict[str, Any]:
        """Look up the chronological per-address dossier for authorized office/management callers."""
        userdata = context.userdata
        principal, denied = _require_office_voice_principal(userdata, "address_get_dossier")
        if denied is not None:
            return denied
        try:
            return core_address_get_dossier(
                userdata.tool_ctx,
                principal=principal,
                service_address=service_address,
            )
        except Exception as exc:
            raise ToolError("Address dossier lookup is temporarily unavailable.") from exc

    @function_tool
    async def warranty_list_and_log_deficiency(
        self,
        context: TLPRunContext,
    ) -> dict[str, Any]:
        """List existing warranty and deficiency records with total cost (strictly read-only)."""
        userdata = context.userdata
        principal, denied = _require_office_voice_principal(
            userdata, "warranty_list_and_log_deficiency"
        )
        if denied is not None:
            return denied
        try:
            return core_warranty_list_and_log_deficiency(
                userdata.tool_ctx,
                principal=principal,
                list_only=True,
            )
        except Exception as exc:
            raise ToolError("Warranty deficiency lookup is temporarily unavailable.") from exc

    @function_tool
    async def generate_daily_brief(
        self,
        context: TLPRunContext,
        brief_date: str | None = None,
    ) -> dict[str, Any]:
        """Generate a role-scoped Daily Brief for authorized office/owner/admin callers."""
        userdata = context.userdata
        principal, denied = _require_office_voice_principal(userdata, "generate_daily_brief")
        if denied is not None:
            return denied
        try:
            return core_generate_daily_brief(
                userdata.tool_ctx,
                principal=principal,
                brief_date=brief_date,
            )
        except Exception as exc:
            raise ToolError("Daily brief generation is temporarily unavailable.") from exc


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
    """Create the LiveKit AgentServer using LiveKit Inference, TurnDetector, and BVCTelephony."""
    server = AgentServer()

    @server.rtc_session(agent_name="tlp-livekit-agent")
    async def entrypoint(ctx: JobContext) -> None:
        await ctx.connect()
        local_store: Store | SurrealStore | None = None
        if tool_ctx is None:
            surreal_url = os.getenv("TLP_SURREAL_URL", "").strip()
            local_store = (
                SurrealStore(surreal_url)
                if surreal_url
                else Store(os.getenv("TLP_DB_PATH", "./tlp_dev.sqlite3"))
            )
            seed_file = os.getenv("TLP_SEED_FILE", "")
            if seed_file:
                local_store.seed_from_file(seed_file)

            async def _close_store(_reason: str = "") -> None:
                local_store.close()

            ctx.add_shutdown_callback(_close_store)
            active_tool_ctx = TLPToolContext(
                store=local_store,
                office_transfer_target=os.getenv("TLP_OFFICE_TRANSFER_URI", "tel:+10000000000"),
            )
        else:
            active_tool_ctx = tool_ctx

        participant = await ctx.wait_for_participant()
        attrs = participant.attributes or {}
        raw_phone = attrs.get("sip.phoneNumber", "")
        caller_phone = normalize_phone_e164(raw_phone)
        dialed_phone = normalize_phone_e164(attrs.get("sip.trunkPhoneNumber", ""))
        crew_number = normalize_phone_e164(os.getenv("TLP_CREW_PHONE_NUMBER", ""))
        is_crew_line = bool(crew_number and dialed_phone == crew_number)
        active_worker = active_tool_ctx.store.get_active_worker(caller_phone)

        if active_tool_ctx.store.is_blocked(caller_phone):
            active_tool_ctx.store.append_audit(
                actor=caller_phone or "unknown",
                action="livekit.call.rejected_blocked",
                target_id=ctx.room.name,
                details={},
            )
            await ctx.delete_room()
            return

        if is_crew_line and active_worker is None:
            active_tool_ctx.store.append_audit(
                actor=caller_phone or "unknown",
                action="livekit.call.rejected_crew_line",
                target_id=ctx.room.name,
                details={"dialed_phone": dialed_phone},
            )
            await ctx.delete_room()
            return

        userdata = TLPLiveKitUserData(
            tool_ctx=active_tool_ctx,
            caller_phone=caller_phone,
            room_name=ctx.room.name,
            sip_participant_identity=participant.identity,
            livekit_api=ctx.api,
        )

        sip_caller = is_sip_participant(participant)
        session_kwargs = build_session_kwargs()
        session_kwargs["ivr_detection"] = is_ivr_detection_enabled()
        if not sip_caller:
            session_kwargs["video_sampler"] = VoiceActivityVideoSampler(
                speaking_fps=1.0,
                silent_fps=0.3,
            )

        session: AgentSession[TLPLiveKitUserData] = AgentSession(
            userdata=userdata,
            **session_kwargs,
        )

        avatar = build_avatar_session(participant=participant)
        if avatar is not None:
            await avatar.start(session, room=ctx.room)

        initial_agent: Agent = (
            CrewUpdateAgent()
            if (is_crew_line and active_worker is not None)
            else TriageAgent(allow_crew_handoff=active_worker is not None)
        )
        await session.start(
            agent=initial_agent,
            room=ctx.room,
            record=build_recording_options(),
            room_options=room_io.RoomOptions(
                video_input=not sip_caller,
                audio_input=room_io.AudioInputOptions(
                    noise_cancellation=(
                        noise_cancellation.BVCTelephony() if sip_caller else noise_cancellation.BVC()
                    ),
                ),
            ),
        )

        bg_audio = build_background_audio()
        if bg_audio is not None:
            await bg_audio.start(room=ctx.room, agent_session=session)

            async def _close_bg_audio(_reason: str = "") -> None:
                await bg_audio.aclose()

            ctx.add_shutdown_callback(_close_bg_audio)

    return server


__all__ = [
    "CrewUpdateAgent",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_STT_MODEL",
    "DEFAULT_TTS_MODEL",
    "LeadIntakeAgent",
    "OfficeAssistantAgent",
    "TLPLiveKitUserData",
    "TriageAgent",
    "create_server",
    "registered_domain_tool_names",
    "transfer_sip_caller",
]
