"""Contender A: LiveKit voice agent."""

from tlp_livekit_agent.agent import (
    CrewUpdateAgent,
    LeadIntakeAgent,
    TLPLiveKitUserData,
    TriageAgent,
    create_server,
    registered_domain_tool_names,
    transfer_sip_caller,
)
from tlp_livekit_agent.avatar import (
    DEFAULT_AVATAR_MODEL,
    build_avatar_session,
    is_sip_participant,
)
from tlp_livekit_agent.intake import (
    INTAKE_TASK_IDS,
    INTAKE_TASK_IDS_WITH_EMAIL,
    build_lead_intake_task_group,
    extract_intake_fields,
    persist_intake_results,
)
from tlp_livekit_agent.models_config import (
    DEFAULT_GEMINI_LIVE_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_OPENAI_REALTIME_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    ModelProfile,
    VALID_MODEL_PROFILES,
    build_session_kwargs,
    resolve_model_profile,
)
from tlp_livekit_agent.telephony import (
    AMDDecision,
    build_amd_detector,
    build_background_audio,
    build_recording_options,
    build_warm_transfer_task,
    classify_amd_outcome,
    is_ivr_detection_enabled,
)

__all__ = [
    "AMDDecision",
    "CrewUpdateAgent",
    "DEFAULT_AVATAR_MODEL",
    "DEFAULT_GEMINI_LIVE_MODEL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_OPENAI_REALTIME_MODEL",
    "DEFAULT_STT_MODEL",
    "DEFAULT_TTS_MODEL",
    "INTAKE_TASK_IDS",
    "INTAKE_TASK_IDS_WITH_EMAIL",
    "LeadIntakeAgent",
    "ModelProfile",
    "TLPLiveKitUserData",
    "TriageAgent",
    "VALID_MODEL_PROFILES",
    "build_amd_detector",
    "build_avatar_session",
    "build_background_audio",
    "build_lead_intake_task_group",
    "build_recording_options",
    "build_session_kwargs",
    "build_warm_transfer_task",
    "classify_amd_outcome",
    "create_server",
    "extract_intake_fields",
    "is_ivr_detection_enabled",
    "is_sip_participant",
    "persist_intake_results",
    "registered_domain_tool_names",
    "resolve_model_profile",
    "transfer_sip_caller",
]
