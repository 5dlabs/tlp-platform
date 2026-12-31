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

    # WarmTransferTask / CreateSIPParticipantRequest expects E.164 or sip: URI (not tel:).
    dial_target = transfer_to.strip()
    if dial_target.lower().startswith("tel:"):
        dial_target = dial_target[4:].strip()

    caller_label = caller_name.strip() if caller_name else "a caller"
    briefing = (
        f"Briefly introduce {caller_label} to Barbara or Christine at Three Little Pigs Masonry. "
        f"Reason for transfer: {reason}. Never disclose internal subcontractor costs or credentials."
    )
    return WarmTransferTask(
        sip_call_to=dial_target,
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
    "build_amd_detector",
    "build_background_audio",
    "build_recording_options",
    "build_warm_transfer_task",
    "classify_amd_outcome",
    "is_ivr_detection_enabled",
]
