"""Prebuilt voice intake workflows using ``livekit.agents.beta.workflows.TaskGroup``.

Collects caller name, service address (with confirmation), callback phone number,
and optional email address using LiveKit's structured multi-step workflow tasks,
then persists the result through ``tlp_core.tools.create_quote_request``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from livekit.agents import NOT_GIVEN, NotGivenOr, llm
from livekit.agents.beta.workflows import (
    GetAddressTask,
    GetEmailTask,
    GetNameTask,
    GetPhoneNumberTask,
    TaskGroup,
)

from tlp_core.tools import (
    TLPToolContext,
    create_quote_request as core_create_quote_request,
)

INTAKE_TASK_IDS: tuple[str, ...] = ("name", "address", "phone")
INTAKE_TASK_IDS_WITH_EMAIL: tuple[str, ...] = ("name", "address", "phone", "email")


def build_lead_intake_task_group(
    *,
    chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
    include_email: bool = False,
    summarize_chat_ctx: bool = True,
) -> TaskGroup:
    """Build a ``TaskGroup`` for structured masonry quote intake.

    Pass ``summarize_chat_ctx=False`` on speech-to-speech realtime sessions
    because LiveKit 1.9.7 asserts ``isinstance(session.llm, llm.LLM)`` when summarizing.
    """
    group = TaskGroup(summarize_chat_ctx=summarize_chat_ctx, chat_ctx=chat_ctx)
    group.add(
        lambda: GetNameTask(first_name=True, last_name=True),
        id="name",
        description="Collect the caller's first and last name.",
    )
    group.add(
        lambda: GetAddressTask(require_confirmation=True),
        id="address",
        description="Collect and confirm the masonry service street address.",
    )
    group.add(
        lambda: GetPhoneNumberTask(),
        id="phone",
        description="Collect or confirm the caller's callback phone number.",
    )
    if include_email:
        group.add(
            lambda: GetEmailTask(),
            id="email",
            description="Collect an optional email address for the written estimate.",
        )
    return group


def _format_name(name_result: Any) -> str:
    if isinstance(name_result, str):
        return name_result.strip()
    parts = [
        getattr(name_result, "first_name", None),
        getattr(name_result, "middle_name", None),
        getattr(name_result, "last_name", None),
    ]
    return " ".join(part.strip() for part in parts if isinstance(part, str) and part.strip())


def extract_intake_fields(
    task_results: Mapping[str, Any],
    *,
    fallback_phone: str = "",
) -> dict[str, str]:
    """Normalize ``TaskGroupResult.task_results`` into plain strings for ``tlp_core``."""
    name_obj = task_results.get("name")
    address_obj = task_results.get("address")
    phone_obj = task_results.get("phone")
    email_obj = task_results.get("email")

    caller_name = _format_name(name_obj) if name_obj is not None else ""
    service_address = (
        address_obj.strip()
        if isinstance(address_obj, str)
        else str(getattr(address_obj, "address", "") or "").strip()
    )
    caller_phone = (
        phone_obj.strip()
        if isinstance(phone_obj, str)
        else str(getattr(phone_obj, "phone_number", "") or "").strip()
    ) or fallback_phone
    email_address = (
        email_obj.strip()
        if isinstance(email_obj, str)
        else str(getattr(email_obj, "email_address", "") or "").strip()
    )

    fields = {
        "caller_name": caller_name or "Unknown Caller",
        "service_address": service_address,
        "caller_phone": caller_phone or "unknown",
    }
    if email_address:
        fields["email_address"] = email_address
    return fields


def persist_intake_results(
    tool_ctx: TLPToolContext,
    task_results: Mapping[str, Any],
    *,
    project_summary: str,
    preferred_window: str | None = None,
    fallback_phone: str = "",
) -> dict[str, Any]:
    """Persist structured ``TaskGroup`` intake results via ``tlp_core.tools.create_quote_request``."""
    fields = extract_intake_fields(task_results, fallback_phone=fallback_phone)
    summary = project_summary.strip()
    if fields.get("email_address"):
        summary = f"{summary} (Email: {fields['email_address']})"

    draft = core_create_quote_request(
        tool_ctx,
        caller_name=fields["caller_name"],
        caller_phone=fields["caller_phone"],
        service_address=fields["service_address"],
        project_summary=summary,
        preferred_window=preferred_window,
    )
    if fields.get("email_address"):
        draft["email_address"] = fields["email_address"]
    return draft


__all__ = [
    "INTAKE_TASK_IDS",
    "INTAKE_TASK_IDS_WITH_EMAIL",
    "build_lead_intake_task_group",
    "extract_intake_fields",
    "persist_intake_results",
]
