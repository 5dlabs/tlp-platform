"""Single-job, strictly cost-free subcontractor dispatch packet builder.

Implements David Fritz's field-operations boundary:
- Subcontractors receive ONLY the single assigned job's work order and scope/photo packet.
- Zero pricing, zero margins, zero sub rates, and zero visibility into any other tendered,
  in-progress, completed, or deficiency jobs.
- Draft-only: stages both the Work Order draft and the outbound SMS/email notification draft
  in ``pending_office_review`` — never sends live messages automatically.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from tlp_core.access import Principal, require_role
from tlp_core.documents import generate_work_order_document
from tlp_core.security import normalize_phone_e164
from tlp_core.tools import TLPToolContext, _draft_attr

_DOLLAR_AMOUNT_RE = re.compile(r"\$\s*[0-9][0-9,]*(?:\.[0-9]+)?")
_SENSITIVE_FINANCIAL_RE = re.compile(
    r"\b(?:margin|margins|markup|markups|profit|profits|sub[\s-]?rate|sub[\s-]?rates|"
    r"unit\s+cost|job\s+cost|cost|costs|price|prices|pricing|budget|budgets|"
    r"subtotal|hst|invoice\s+amount|contract\s+value|contract\s+amount)\b"
    r"(?:\s*[:=]?\s*[0-9][0-9,]*(?:\.[0-9]+)?%?)?",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def scrub_cost_and_margin_text(text: str) -> str:
    """Remove dollar amounts, ``$`` signs, and cost/margin/pricing tokens from field text."""
    cleaned = _DOLLAR_AMOUNT_RE.sub("[REDACTED]", text)
    cleaned = cleaned.replace("$", "")
    cleaned = _SENSITIVE_FINANCIAL_RE.sub("[REDACTED]", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _sanitize_photo_refs(photo_refs: list[str] | None) -> list[str]:
    if not photo_refs:
        return []
    seen: set[str] = set()
    cleaned_refs: list[str] = []
    for raw in photo_refs:
        ref = scrub_cost_and_margin_text(str(raw).strip())
        if ref and ref not in seen:
            seen.add(ref)
            cleaned_refs.append(ref)
    return cleaned_refs


def build_subcontractor_job_packet(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    job_number: str,
    owner_name: str,
    service_address: str,
    primary_contact_phone: str,
    owner_email: str,
    work_to_be_performed: str,
    sub_name: str,
    sub_phone: str,
    sub_email: str = "",
    photo_refs: list[str] | None = None,
) -> dict[str, Any]:
    """Build a strictly cost-free, single-job subcontractor Work Order + notification draft packet."""
    if err := require_role(principal, "generate_work_order_document"):
        return err

    clean_job_number = job_number.strip().upper()
    clean_owner_name = owner_name.strip()
    clean_address = service_address.strip()
    clean_contact_phone = primary_contact_phone.strip()
    clean_owner_email = owner_email.strip()
    clean_sub_name = sub_name.strip()
    clean_sub_phone = normalize_phone_e164(sub_phone)
    clean_sub_email = sub_email.strip()

    if not (clean_job_number and clean_owner_name and clean_address and clean_sub_name and work_to_be_performed.strip()):
        return {"ok": False, "error": "invalid_input"}
    if not clean_sub_phone:
        return {"ok": False, "error": "invalid_phone"}
    if ctx.store.is_blocked(clean_sub_phone):
        return {"ok": False, "error": "blocked"}

    scrubbed_scope = scrub_cost_and_margin_text(work_to_be_performed)
    if not scrubbed_scope:
        return {"ok": False, "error": "invalid_input"}
    clean_photos = _sanitize_photo_refs(photo_refs)

    wo_result = generate_work_order_document(
        ctx,
        principal=principal,
        job_reference=clean_job_number,
        owner_name=clean_owner_name,
        service_address=clean_address,
        primary_contact_phone=clean_contact_phone,
        email=clean_owner_email,
        work_to_be_performed=scrubbed_scope,
    )
    if not wo_result.get("ok"):
        return wo_result

    work_order_draft_id = str(wo_result["draft_id"])
    draft_type: Literal["customer_email", "sms_outbound"] = (
        "customer_email" if clean_sub_email else "sms_outbound"
    )
    channel = "email" if clean_sub_email else "sms"

    photo_line = f" Site photos: {', '.join(clean_photos)}." if clean_photos else ""
    message_body = scrub_cost_and_margin_text(
        f"Hi {clean_sub_name}, here is your work order packet for Job {clean_job_number} at "
        f"{clean_address} (Site contact: {clean_owner_name}, {clean_contact_phone}). "
        f"Scope: {scrubbed_scope}.{photo_line}"
    )
    subject = scrub_cost_and_margin_text(f"Work Order {clean_job_number} — {clean_address}")

    dispatch_payload: dict[str, Any] = {
        "job_number": clean_job_number,
        "work_order_draft_id": work_order_draft_id,
        "channel": channel,
        "to_name": clean_sub_name,
        "to_phone": clean_sub_phone,
        "to_email": clean_sub_email,
        "service_address": clean_address,
        "site_contact_name": clean_owner_name,
        "site_contact_phone": clean_contact_phone,
        "subject": subject,
        "message_body": message_body,
        "work_to_be_performed": scrubbed_scope,
        "photo_refs": clean_photos,
        "single_job_isolated": True,
        "cost_free": True,
    }

    dispatch_record = ctx.store.create_draft(
        draft_type=draft_type,
        payload=dispatch_payload,
        created_by_phone=principal.phone_e164,
        audit_actor=principal.phone_e164 or principal.role,
        audit_action="tool.build_subcontractor_job_packet",
        audit_details={
            "job_number": clean_job_number,
            "sub_name": clean_sub_name,
            "sub_phone": clean_sub_phone,
            "work_order_draft_id": work_order_draft_id,
            "channel": channel,
            "single_job_isolated": True,
            "cost_free": True,
        },
    )

    return {
        "ok": True,
        "work_order_draft_id": work_order_draft_id,
        "dispatch_draft_id": str(_draft_attr(dispatch_record, "draft_id")),
        "sub_name": clean_sub_name,
        "sub_phone": clean_sub_phone,
        "job_number": clean_job_number,
        "single_job_isolated": True,
        "cost_free": True,
    }


__all__ = [
    "build_subcontractor_job_packet",
    "scrub_cost_and_margin_text",
]
