"""Application-owned tool functions shared directly by both voice agent contenders.

Invariants:
- Both LiveKit (Contender A) and OpenAI Native SIP (Contender B) call these exact functions.
- Every tool call appends an audit_log record (atomically with draft creation when mutating).
- Draft-only mutations: zero direct writes to QuickBooks Online or financial ledgers.
- Crew updates require an active phone-allowlisted worker in Store.
- Customer job lookups enforce caller phone ownership and return compact, cost-free facts only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from tlp_core.adapters import CalendarAdapter, JobberAdapter, StubCalendarAdapter, StubJobberAdapter
from tlp_core.models import CallTransferRequest, CrewUpdateDraft, QuoteRequestDraft
from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store

if TYPE_CHECKING:
    from tlp_core.surreal_store import SurrealStore

TOOL_NAMES: tuple[str, ...] = (
    "create_quote_request",
    "check_availability",
    "lookup_job_status",
    "log_crew_update_draft",
    "request_office_transfer",
    "check_service_area_and_scope",
    "log_after_hours_callback",
    "list_my_jobs_today",
    "log_crew_hours_draft",
)


def _draft_attr(record: Any, key: str) -> Any:
    return record[key] if isinstance(record, dict) else getattr(record, key)


@dataclass
class TLPToolContext:
    store: Store | SurrealStore
    jobber: JobberAdapter = field(default_factory=StubJobberAdapter)
    calendar: CalendarAdapter = field(default_factory=StubCalendarAdapter)
    office_transfer_target: str = "tel:+10000000000"
    photo_upload_base_url: str = ""


def create_quote_request(
    ctx: TLPToolContext,
    *,
    caller_name: str,
    caller_phone: str,
    service_address: str,
    project_summary: str,
    preferred_window: str | None = None,
) -> dict[str, Any]:
    """Capture a new masonry quote request as a pending_office_review draft."""
    normalized_phone = normalize_phone_e164(caller_phone)
    draft_input = QuoteRequestDraft(
        caller_name=caller_name.strip(),
        caller_phone=normalized_phone or caller_phone.strip(),
        service_address=service_address.strip(),
        project_summary=project_summary.strip(),
        preferred_window=preferred_window.strip() if preferred_window else None,
    )
    record = ctx.store.create_draft(
        draft_type="quote_request",
        payload=draft_input.model_dump(),
        created_by_phone=draft_input.caller_phone,
        audit_actor=draft_input.caller_phone,
        audit_action="tool.create_quote_request",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "message": "Quote request saved for office review.",
    }


def check_availability(
    ctx: TLPToolContext,
    *,
    date_hint: str | None = None,
    actor: str = "caller",
) -> dict[str, Any]:
    """Read upcoming estimator visit windows."""
    slots = ctx.calendar.get_availability(date_hint=date_hint)
    ctx.store.append_audit(
        actor=actor,
        action="tool.check_availability",
        target_id=None,
        details={"date_hint": date_hint, "slot_count": len(slots)},
    )
    return {
        "ok": True,
        "slots": [slot.model_dump() for slot in slots],
    }


def lookup_job_status(
    ctx: TLPToolContext,
    *,
    job_reference: str,
    caller_phone: str,
) -> dict[str, Any]:
    """Read-only customer-safe job status lookup enforcing caller phone ownership."""
    normalized_phone = normalize_phone_e164(caller_phone)
    normalized_ref = job_reference.strip().upper()
    record = ctx.jobber.lookup_job(job_reference=normalized_ref)
    if record is None:
        ctx.store.append_audit(
            actor=normalized_phone or "caller",
            action="tool.lookup_job_status",
            target_id=normalized_ref,
            details={"found": False},
        )
        return {
            "ok": False,
            "error": "job_not_found",
            "message": "No matching job was found for that reference.",
        }

    owner_phone = normalize_phone_e164(record.customer_phone_e164)
    if not normalized_phone or normalized_phone != owner_phone:
        ctx.store.append_audit(
            actor=normalized_phone or "caller",
            action="tool.lookup_job_status",
            target_id=normalized_ref,
            details={"found": False, "reason": "phone_mismatch"},
        )
        return {
            "ok": False,
            "error": "job_not_found",
            "message": "No matching job was found for that reference.",
        }

    ctx.store.append_audit(
        actor=normalized_phone,
        action="tool.lookup_job_status",
        target_id=normalized_ref,
        details={"found": True},
    )
    return {
        "ok": True,
        "job": record.summary.model_dump(),
    }


def log_crew_update_draft(
    ctx: TLPToolContext,
    *,
    worker_phone: str,
    job_reference: str,
    summary: str,
    hours_reported: float | None = None,
    materials_note: str | None = None,
) -> dict[str, Any]:
    """Log a draft crew field update for an allowlisted worker. Never posts to QuickBooks."""
    normalized_phone = normalize_phone_e164(worker_phone)
    worker = ctx.store.get_active_worker(normalized_phone)
    if worker is None:
        ctx.store.append_audit(
            actor=normalized_phone or "unknown",
            action="tool.log_crew_update_draft.denied",
            target_id=job_reference.strip().upper(),
            details={"reason": "phone_not_allowlisted"},
        )
        return {
            "ok": False,
            "error": "unauthorized_worker",
            "message": "This phone number is not authorized to submit crew updates.",
        }

    draft_input = CrewUpdateDraft(
        worker_phone=worker.phone_e164,
        job_reference=job_reference.strip().upper(),
        summary=summary.strip(),
        hours_reported=hours_reported,
        materials_note=materials_note.strip() if materials_note else None,
    )
    record = ctx.store.create_draft(
        draft_type="crew_update",
        payload=draft_input.model_dump(),
        created_by_phone=worker.phone_e164,
        audit_actor=worker.phone_e164,
        audit_action="tool.log_crew_update_draft",
        audit_details={
            "worker_name": worker.name,
            "job_reference": draft_input.job_reference,
        },
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "worker_name": worker.name,
        "message": "Crew update saved as a draft for office review. Nothing was posted to accounting.",
    }


def request_office_transfer(
    ctx: TLPToolContext,
    *,
    caller_phone: str,
    reason: str,
    caller_name: str | None = None,
    urgency: Literal["normal", "urgent"] = "normal",
) -> dict[str, Any]:
    """Record a structured handoff summary and return the office transfer target."""
    normalized_phone = normalize_phone_e164(caller_phone)
    transfer_input = CallTransferRequest(
        caller_phone=normalized_phone or caller_phone.strip(),
        caller_name=caller_name.strip() if caller_name else None,
        reason=reason.strip(),
        urgency=urgency,
    )
    record = ctx.store.create_draft(
        draft_type="office_transfer",
        payload=transfer_input.model_dump(),
        created_by_phone=transfer_input.caller_phone,
        audit_actor=transfer_input.caller_phone,
        audit_action="tool.request_office_transfer",
        audit_details={"urgency": transfer_input.urgency, "target": ctx.office_transfer_target},
    )
    return {
        "ok": True,
        "transfer_id": _draft_attr(record, "draft_id"),
        "target_uri": ctx.office_transfer_target,
        "message": "Transfer summary logged for Barbara or Christine.",
    }
