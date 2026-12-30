"""Contender B: OpenAI Native SIP voice agent and Phase 2 multi-channel SDK capabilities."""

from tlp_openai_sip.agent import (
    CallRegistry,
    DEFAULT_TURN_DETECTION,
    FORBIDDEN_SIP_TURN_DETECTION_KEYS,
    SESSION_SETTINGS,
    accept_call,
    build_accept_payload,
    build_agents,
    caller_phone_from_sip_headers,
    create_outbound_call,
    hangup_call,
    observe_call,
    phone_from_sip_uri,
    registered_tool_names,
    reject_call,
    sensitive_leak_guardrail,
    sip_header_value,
    starting_agent,
    validate_sip_turn_detection,
)
from tlp_openai_sip.guardrails import (
    draft_only_tool_input_guardrail,
    prompt_injection_input_guardrail,
    scrub_sensitive_tool_output_guardrail,
)
from tlp_openai_sip.mcp_client import (
    build_tlp_mcp_server,
    make_approval_policy,
    make_caller_tool_filter,
)
from tlp_openai_sip.memory import SurrealSession, build_compaction_session
from tlp_openai_sip.multimodal import (
    IsolatedVMComputer,
    build_office_assistant_agent,
    build_photo_annotation_agent,
    build_receipt_ocr_agent,
    build_sms_parser_agent,
    extract_sms_crew_update,
)
from tlp_openai_sip.tracing import TLPAuditTracingProcessor

__all__ = [
    "CallRegistry",
    "DEFAULT_TURN_DETECTION",
    "FORBIDDEN_SIP_TURN_DETECTION_KEYS",
    "IsolatedVMComputer",
    "SESSION_SETTINGS",
    "SurrealSession",
    "TLPAuditTracingProcessor",
    "accept_call",
    "build_accept_payload",
    "build_agents",
    "build_compaction_session",
    "build_office_assistant_agent",
    "build_photo_annotation_agent",
    "build_receipt_ocr_agent",
    "build_sms_parser_agent",
    "build_tlp_mcp_server",
    "caller_phone_from_sip_headers",
    "create_outbound_call",
    "draft_only_tool_input_guardrail",
    "extract_sms_crew_update",
    "hangup_call",
    "make_approval_policy",
    "make_caller_tool_filter",
    "observe_call",
    "phone_from_sip_uri",
    "prompt_injection_input_guardrail",
    "registered_tool_names",
    "reject_call",
    "scrub_sensitive_tool_output_guardrail",
    "sensitive_leak_guardrail",
    "sip_header_value",
    "starting_agent",
    "validate_sip_turn_detection",
]
