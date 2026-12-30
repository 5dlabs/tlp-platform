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
    phone_from_sip_uri,
    registered_tool_names,
    reject_call,
    sensitive_leak_guardrail,
    sip_header_value,
    starting_agent,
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
    "phone_from_sip_uri",
    "registered_tool_names",
    "reject_call",
    "sensitive_leak_guardrail",
    "sip_header_value",
    "starting_agent",
    "validate_sip_turn_detection",
]
