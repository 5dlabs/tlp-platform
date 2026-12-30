"""First-class MCP Streamable HTTP client with per-caller dynamic filtering and approvals."""

from __future__ import annotations

from typing import Any

from agents.mcp import MCPServerStreamableHttp, ToolFilterContext

from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_openai_sip.guardrails import (
    draft_only_tool_input_guardrail,
    scrub_sensitive_tool_output_guardrail,
)

CREW_ONLY_TOOLS = frozenset({"log_crew_update_draft"})
APPROVAL_REQUIRED_EXACT = frozenset({"create_quote_request", "log_crew_update_draft"})


def make_caller_tool_filter(
    caller_phone: str,
    store: Store | SurrealStore,
):
    """Build a dynamic MCP ToolFilter hiding all tools from blocked callers and crew tools from non-crew."""
    normalized = normalize_phone_e164(caller_phone)

    def _filter(ctx: ToolFilterContext, tool: Any) -> bool:
        del ctx
        if normalized and store.is_blocked(normalized):
            return False
        tool_name = str(getattr(tool, "name", "") or "")
        is_crew_tool = tool_name in CREW_ONLY_TOOLS or tool_name.startswith("crew_")
        if is_crew_tool:
            return bool(normalized) and store.get_active_worker(normalized) is not None
        return True

    return _filter


def make_approval_policy() -> dict[str, Any]:
    """Require human approval for mutating/proposal MCP tools."""
    return {
        "always": {
            "tool_names": sorted(APPROVAL_REQUIRED_EXACT),
        }
    }


def build_tlp_mcp_server(
    url: str,
    *,
    caller_phone: str,
    store: Store | SurrealStore,
    headers: dict[str, str] | None = None,
    name: str = "tlp-mcp",
) -> MCPServerStreamableHttp:
    """Create an MCPServerStreamableHttp client enforcing allowlist filtering and guardrails."""
    params: dict[str, Any] = {"url": url}
    if headers:
        params["headers"] = dict(headers)

    return MCPServerStreamableHttp(
        params=params,  # type: ignore[arg-type]
        name=name,
        cache_tools_list=True,
        tool_filter=make_caller_tool_filter(caller_phone, store),
        require_approval=make_approval_policy(),  # type: ignore[arg-type]
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )


__all__ = [
    "APPROVAL_REQUIRED_EXACT",
    "CREW_ONLY_TOOLS",
    "build_tlp_mcp_server",
    "make_approval_policy",
    "make_caller_tool_filter",
]
