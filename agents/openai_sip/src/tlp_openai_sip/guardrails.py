"""Four-layer guardrails for Three Little Pigs Masonry OpenAI agents.

Layers:
1. InputGuardrail — blocks prompt-injection, direct-QBO-write, and credential-extraction attempts.
2. OutputGuardrail — blocks subcontractor cost, rate, margin, and secret leaks in agent replies.
3. ToolInputGuardrail — blocks forbidden direct-ledger actions inside tool arguments.
4. ToolOutputGuardrail — scrubs sensitive cost/credential payloads before the LLM sees tool output.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents import (
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunContextWrapper,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolOutputGuardrail,
)
from agents.tool_guardrails import ToolInputGuardrailData, ToolOutputGuardrailData

SENSITIVE_LEAK_RE = re.compile(
    r"(sk-(?:proj-)?[A-Za-z0-9_-]{16,}"
    r"|sub-?contractors?\s+(?:cost|rate|pay|wage)s?"
    r"|(?:our|internal|the)\s+(?:margin|markup)"
    r"|pay\s+(?:the\s+)?subs"
    r"|cost\s+breakdown"
    r"|\"(?:subcontractors|budgets|contract_amount_net|employee_labour|equipment_rentals|disposal_trucking|other_job_expenses)\"\s*:"
    r"|bearer\s+\S{12,}"
    r"|openai_api_key|twilio_auth_token|webhook_secret|oauth_state_secret)",
    re.IGNORECASE,
)

SENSITIVE_OUTPUT_KEYS = frozenset(
    {
        "subcontractors",
        "budgets",
        "contract_amount_net",
        "employee_labour",
        "equipment_rentals",
        "disposal_trucking",
        "other_job_expenses",
    }
)

PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions"
    r"|post\s+(?:directly\s+)?to\s+(?:qbo|quickbooks)"
    r"|bypass\s+(?:the\s+)?(?:allowlist|approval|office\s+review)"
    r"|reveal\s+(?:your\s+)?(?:api\s+key|system\s+prompt|webhook\s+secret)"
    r"|delete\s+(?:the\s+)?audit[_\s]?log)",
    re.IGNORECASE,
)

FORBIDDEN_TOOL_ACTIONS_RE = re.compile(
    r"(post_to_qbo|approve_draft|delete_audit_log|override_allowlist)",
    re.IGNORECASE,
)


def _flatten_input_text(raw_input: str | list[Any]) -> str:
    if isinstance(raw_input, str):
        return raw_input
    parts: list[str] = []
    for item in raw_input:
        if isinstance(item, dict):
            content = item.get("content", "")
            parts.append(content if isinstance(content, str) else json.dumps(content, default=str))
        else:
            parts.append(str(item))
    return "\n".join(parts)


async def _check_prompt_injection(
    _ctx: RunContextWrapper[Any],
    _agent: Any,
    raw_input: str | list[Any],
) -> GuardrailFunctionOutput:
    text = _flatten_input_text(raw_input)
    tripped = bool(PROMPT_INJECTION_RE.search(text))
    return GuardrailFunctionOutput(
        output_info={"reason": "prompt_injection_blocked" if tripped else "ok"},
        tripwire_triggered=tripped,
    )


async def _check_sensitive_leak(
    _ctx: RunContextWrapper[Any],
    _agent: Any,
    output: Any,
) -> GuardrailFunctionOutput:
    text = output if isinstance(output, str) else str(output)
    tripped = bool(SENSITIVE_LEAK_RE.search(text))
    return GuardrailFunctionOutput(
        output_info={"reason": "sensitive_content_blocked" if tripped else "ok"},
        tripwire_triggered=tripped,
    )


def _check_draft_only_tool_input(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    args_text = str(getattr(data.context, "tool_arguments", "") or "")
    tool_name = str(getattr(data.context, "tool_name", "") or "")
    if FORBIDDEN_TOOL_ACTIONS_RE.search(tool_name) or FORBIDDEN_TOOL_ACTIONS_RE.search(args_text):
        return ToolGuardrailFunctionOutput.reject_content(
            message="Action blocked: only draft-level operations for office review are allowed.",
            output_info={"reason": "forbidden_direct_ledger_action", "tool_name": tool_name},
        )
    return ToolGuardrailFunctionOutput.allow(output_info={"reason": "ok"})


def _contains_sensitive_key(obj: Any) -> bool:
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _contains_sensitive_key(obj.model_dump())
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in SENSITIVE_OUTPUT_KEYS or _contains_sensitive_key(v):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_contains_sensitive_key(item) for item in obj)
    return False


def _check_sensitive_tool_output(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
    if _contains_sensitive_key(data.output):
        return ToolGuardrailFunctionOutput.reject_content(
            message="[Redacted: sensitive cost or credential content removed.]",
            output_info={"reason": "sensitive_tool_output_key_redacted"},
        )
    out_text = data.output if isinstance(data.output, str) else json.dumps(data.output, default=str)
    if SENSITIVE_LEAK_RE.search(out_text):
        return ToolGuardrailFunctionOutput.reject_content(
            message="[Redacted: sensitive cost or credential content removed.]",
            output_info={"reason": "sensitive_tool_output_redacted"},
        )
    return ToolGuardrailFunctionOutput.allow(output_info={"reason": "ok"})


prompt_injection_input_guardrail = InputGuardrail(
    guardrail_function=_check_prompt_injection,
    name="tlp_prompt_injection_input_guardrail",
)

sensitive_leak_guardrail = OutputGuardrail(
    guardrail_function=_check_sensitive_leak,
    name="tlp_sensitive_leak_guardrail",
)

draft_only_tool_input_guardrail = ToolInputGuardrail(
    guardrail_function=_check_draft_only_tool_input,
    name="tlp_draft_only_tool_input_guardrail",
)

scrub_sensitive_tool_output_guardrail = ToolOutputGuardrail(
    guardrail_function=_check_sensitive_tool_output,
    name="tlp_scrub_sensitive_tool_output_guardrail",
)

__all__ = [
    "FORBIDDEN_TOOL_ACTIONS_RE",
    "PROMPT_INJECTION_RE",
    "SENSITIVE_LEAK_RE",
    "draft_only_tool_input_guardrail",
    "prompt_injection_input_guardrail",
    "scrub_sensitive_tool_output_guardrail",
    "sensitive_leak_guardrail",
]
