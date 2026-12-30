"""Contender B: OpenAI Native SIP voice agent."""

from tlp_openai_sip.agent import (
    CallRegistry,
    DEFAULT_TURN_DETECTION,
    FORBIDDEN_SIP_TURN_DETECTION_KEYS,
    SESSION_SETTINGS,
    accept_call,
    build_accept_payload,
    build_agents,
    caller_phone_from_sip_headers,
    observe_call,
    registered_tool_names,
    sensitive_leak_guardrail,
    validate_sip_turn_detection,
)

__all__ = [
    "CallRegistry",
    "DEFAULT_TURN_DETECTION",
    "FORBIDDEN_SIP_TURN_DETECTION_KEYS",
    "SESSION_SETTINGS",
    "accept_call",
    "build_accept_payload",
    "build_agents",
    "caller_phone_from_sip_headers",
    "observe_call",
    "registered_tool_names",
    "sensitive_leak_guardrail",
    "validate_sip_turn_detection",
]
