"""Telephony helpers for Contender A: warm transfer, background audio, recording, IVR, and AMD.

All optional capabilities default OFF unless their corresponding ``TLP_LIVEKIT_*``
environment flag is explicitly enabled.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

from livekit.agents import NOT_GIVEN, AgentSession, NotGivenOr, llm
from livekit.agents.beta.workflows import WarmTransferTask
from livekit.agents.voice.agent_session import RecordingOptions
from livekit.agents.voice.amd import AMD, AMDCategory
from livekit.agents.voice.background_audio import (
    AudioConfig,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
)

AMDDecision = Literal[
    "human",
    "ivr",
    "voicemail",
    "screening",
    "unavailable",
    "wait",
    "uncertain",
]

_AMD_DECISION_MAP: dict[AMDCategory, AMDDecision] = {
    AMDCategory.HUMAN: "human",
    AMDCategory.MACHINE_IVR: "ivr",
    AMDCategory.MACHINE_VM: "voicemail",
    AMDCategory.MACHINE_SCREENING: "screening",
    AMDCategory.MACHINE_UNAVAILABLE: "unavailable",
    AMDCategory.WAIT: "wait",
    AMDCategory.UNCERTAIN: "uncertain",
}


def _env_flag(name: str, env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def is_ivr_detection_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``TLP_LIVEKIT_IVR_DETECTION=1`` is set (default OFF)."""
    return _env_flag("TLP_LIVEKIT_IVR_DETECTION", env)


def build_warm_transfer_task(
    *,
    transfer_to: str,
    reason: str,
    caller_name: str | None = None,
    chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
    env: Mapping[str, str] | None = None,
) -> WarmTransferTask | None:
    """Build a ``WarmTransferTask`` when ``TLP_LIVEKIT_OUTBOUND_TRUNK_ID`` is configured.

    Returns ``None`` when no outbound SIP trunk ID is set so callers cleanly fall back
    to cold SIP REFER transfer via ``transfer_sip_caller``.
    """
    source = os.environ if env is None else env
    trunk_id = source.get("TLP_LIVEKIT_OUTBOUND_TRUNK_ID", "").strip()
    if not trunk_id:
        return None

    caller_label = caller_name.strip() if caller_name else "a caller"
    briefing = (
        f"Briefly introduce {caller_label} to Barbara or Christine at Three Little Pigs Masonry. "
        f"Reason for transfer: {reason}. Never disclose internal subcontractor costs or credentials."
    )
    return WarmTransferTask(
        sip_call_to=transfer_to,
        sip_trunk_id=trunk_id,
        hold_audio=BuiltinAudioClip.HOLD_MUSIC,
        chat_ctx=chat_ctx,
        extra_instructions=briefing,
    )


def build_background_audio(
    *,
    env: Mapping[str, str] | None = None,
) -> BackgroundAudioPlayer | None:
    """Build a ``BackgroundAudioPlayer`` when ``TLP_LIVEKIT_BACKGROUND_AUDIO=1`` (default OFF)."""
    if not _env_flag("TLP_LIVEKIT_BACKGROUND_AUDIO", env):
        return None
    return BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=0.35),
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.5),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.4),
        ],
    )


def build_recording_options(
    *,
    env: Mapping[str, str] | None = None,
) -> RecordingOptions | Literal[False]:
    """Return ``RecordingOptions`` when ``TLP_LIVEKIT_RECORD=1``, else ``False`` (default OFF)."""
    if not _env_flag("TLP_LIVEKIT_RECORD", env):
        return False
    return RecordingOptions(
        audio=True,
        traces=True,
        logs=True,
        transcript=True,
        redaction=True,
    )


def build_amd_detector(
    session: AgentSession[Any],
    *,
    participant_identity: NotGivenOr[str] = NOT_GIVEN,
    opening_text: str | None = None,
) -> AMD:
    """Create a LiveKit ``AMD`` detector for outbound callback / IVR flows (Phase 4 dialer)."""
    return AMD(
        session,
        participant_identity=participant_identity,
        wait_until_answered=True,
        gate_replies=True,
        opening_text=opening_text,
    )


def classify_amd_outcome(category: AMDCategory) -> AMDDecision:
    """Map LiveKit ``AMDCategory`` to a deterministic TLP call-handling decision."""
    return _AMD_DECISION_MAP[category]


__all__ = [
    "AMDDecision",
    "dial_callback",
    "build_amd_detector",
    "build_background_audio",
    "build_recording_options",
    "build_warm_transfer_task",
    "classify_amd_outcome",
    "is_ivr_detection_enabled",
]


async def dial_callback(
    store,
    draft_id: str,
    expected_hash: str,
    *,
    api,
    session,
    room: str,
    consent_check,
    env: Mapping[str, str] | None = None,
) -> AMDDecision:
    """Worker-only. Requires a started, dedicated session and an approved contact draft."""
    import asyncio
    from livekit.protocol.sip import CreateSIPParticipantRequest
    from livekit.protocol.room import RoomParticipantIdentity

    config = os.environ if env is None else env
    trunk = config.get("TLP_LIVEKIT_OUTBOUND_TRUNK_ID", "").strip()
    if not trunk or not room or not _env_flag("TLP_ENABLE_CALLBACKS", config):
        raise PermissionError("Callbacks disabled")
    row = store.get_draft(draft_id)
    if not row or row["draft_type"] != "callback" or row["state"] != "approved":
        raise PermissionError("Approved callback required")
    data = row["payload"]
    phone = data["phone"]
    job = store.get_job(data["job_number"])
    if (
        not job
        or job.customer_phone_e164 != phone
        or store.is_blocked(phone)
        or consent_check(phone, data["consent_ref"]) is not True
    ):
        raise PermissionError("Destination or consent invalid")
    request = CreateSIPParticipantRequest(
        sip_trunk_id=trunk,
        sip_call_to=phone,
        room_name=room,
        participant_identity=draft_id,
        wait_until_answered=True,
    )

    def transition(state, reason):
        store.transition_draft(
            draft_id,
            expected_content_hash=expected_hash,
            new_state=state,
            actor="dialer",
            actor_role="system_worker",
            reason=reason,
        )

    transition("posting", "claimed")
    attempted = False
    outcome = None
    try:
        async with (
            asyncio.timeout(90),
            AMD(
                session,
                participant_identity=draft_id,
                wait_until_answered=True,
                gate_replies=True,
                screening_instructions=None,
                voicemail_instructions=None,
                ivr_instructions=None,
                human_instructions=None,
            ) as detector,
        ):
            attempted = True
            await api.sip.create_sip_participant(request, timeout=45)
            outcome = classify_amd_outcome((await detector.execute()).category)
        if outcome != "human":
            await api.room.remove_participant(RoomParticipantIdentity(room=room, identity=draft_id))
    except (Exception, asyncio.CancelledError):
        if attempted:
            try:
                await api.room.remove_participant(RoomParticipantIdentity(room=room, identity=draft_id))
            except Exception:
                store.append_audit(
                    actor="dialer", action="callback.cleanup_unconfirmed", target_id=draft_id, details={}
                )
        transition("failed_retryable", "manual reconciliation required")
        raise
    transition("posted", outcome)
    return outcome
