"""Phase 4 domain tools, two-stage Decision Model dispatch, analytics, and role-specific Daily Briefs.

Invariants:
- Zero direct QuickBooks writes, email sends, or live outbound calls: mutating operations produce
  drafts in ``pending_office_review`` (or ``conflict_flagged`` on dedup collisions).
- Customer-facing tools never expose internal costs, margins, or other customers' records.
- Crew tools require an active phone-allowlisted worker.
- Two-stage Decision Model routing always preserves ``raw_utterance`` verbatim alongside
  structured classification metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from tlp_core.models import JobRecordModel, utc_now_iso
from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext, _draft_attr

TORONTO_TZ = ZoneInfo("America/Toronto")

GTA_SERVICE_PREFIXES: frozenset[str] = frozenset({"M", "L"})
SUPPORTED_WORK_TYPES: frozenset[str] = frozenset(
    {
        "chimney",
        "repointing",
        "tuckpointing",
        "brick",
        "stone",
        "parging",
        "steps",
        "retaining_wall",
        "foundation",
        "flashing",
        "masonry",
    }
)

OFFICE_TOOL_BUCKETS: dict[str, tuple[str, ...]] = {
    "reporting": (
        "reports_analyze_waste_and_variance",
        "reports_ar_ap_aging",
        "reports_cash_flow_summary",
        "generate_daily_brief",
    ),
    "invoicing": (
        "invoices_list_status",
        "invoices_get_status",
        "draft_invoice_reminder",
    ),
    "estimating": (
        "attach_customer_photo",
        "generate_estimate_document",
        "check_service_area_and_scope",
    ),
    "crew": (
        "crew_get_schedule",
        "crew_assign_job",
        "log_crew_hours_draft",
        "list_my_jobs_today",
    ),
    "comms": (
        "send_customer_sms_link",
        "place_customer_callback",
        "log_after_hours_callback",
    ),
}


# ── Two-Stage Decision Model Dispatch ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class RoutedDispatch:
    """Output of preliminary Decision Model dispatch (always keeps raw utterance verbatim)."""

    route: str
    confidence: float
    escalate_to_office: bool
    allowed_tools: tuple[str, ...]
    intent_framing: str
    raw_utterance: str
    flags: dict[str, float] = field(default_factory=dict)


def route_with_decision_model(
    raw_utterance: str,
    *,
    confidence_threshold: float = 0.65,
) -> RoutedDispatch:
    """Deterministic local reference implementation of two-stage Decision Model dispatch.

    Phase 4 swaps the scoring call for hosted ``d1`` / ``google/gemini-decision-1`` while
    keeping this exact contract: start the downstream worker LLM as a clean new turn with
    tailored ``intent_framing`` and 3-5 pruned ``allowed_tools``, never dropping ``raw_utterance``.
    """
    text = raw_utterance.strip()
    lower = text.lower()

    if any(k in lower for k in ("invoice", "overdue", "unpaid", "aging", "receivable")):
        route, conf = "invoicing", 0.9
        framing = "Handle invoice status or accounts-receivable inquiry (read-only or draft reminder)."
    elif any(k in lower for k in ("waste", "variance", "overrun", "budget", "profit", "brief", "report")):
        route, conf = "reporting", 0.88
        framing = "Generate internal financial variance analytics or role-specific Daily Brief."
    elif any(k in lower for k in ("estimate", "quote", "photo", "chimney", "brick", "parging")):
        route, conf = "estimating", 0.86
        framing = "Pre-draft a customer-linked masonry estimate or attach incoming site photos."
    elif any(k in lower for k in ("crew", "schedule", "hours", "shift", "who is working", "assigned")):
        route, conf = "crew", 0.87
        framing = "Handle crew scheduling, dispatch assignments, or allowlisted hours drafts."
    elif any(k in lower for k in ("call back", "callback", "sms", "text", "after hours")):
        route, conf = "comms", 0.82
        framing = "Stage an outbound SMS/RCS link or callback draft for office approval."
    else:
        route, conf = "reporting", 0.45
        framing = "Intent confidence is low; summarize clearly and escalate to office review."

    flags = {
        "is_urgent": 0.9 if any(k in lower for k in ("leak", "urgent", "emergency", "water")) else 0.1,
        "needs_clarification": 0.8 if len(text.split()) < 3 else 0.15,
        "duplicate_receipt_risk": 0.7 if "duplicate" in lower or "same receipt" in lower else 0.05,
    }
    return RoutedDispatch(
        route=route,
        confidence=conf,
        escalate_to_office=conf < confidence_threshold,
        allowed_tools=OFFICE_TOOL_BUCKETS[route],
        intent_framing=framing,
        raw_utterance=raw_utterance,
        flags=flags,
    )


# ── Customer & Outbound Voice Tools ─────────────────────────────────────────────────────────


def check_service_area_and_scope(postal_code: str, work_description: str) -> dict[str, Any]:
    """Verify GTA postal prefix and masonry work type before booking an estimator visit."""
    clean_postal = postal_code.strip().upper().replace(" ", "")
    in_area = bool(clean_postal) and clean_postal[0] in GTA_SERVICE_PREFIXES
    lower = work_description.lower()
    matched_types = sorted(w for w in SUPPORTED_WORK_TYPES if w in lower)
    return {
        "ok": True,
        "in_service_area": in_area,
        "matched_work_types": matched_types,
        "supported": in_area and bool(matched_types),
    }


def book_estimate_visit(
    ctx: TLPToolContext,
    *,
    caller_name: str,
    caller_phone: str,
    service_address: str,
    preferred_window: str,
    work_summary: str,
) -> dict[str, Any]:
    """Propose an estimator visit slot as a draft pending office confirmation."""
    phone = normalize_phone_e164(caller_phone)
    record = ctx.store.create_draft(
        draft_type="quote_request",
        payload={
            "kind": "estimate_visit",
            "caller_name": caller_name.strip(),
            "caller_phone": phone or caller_phone.strip(),
            "service_address": service_address.strip(),
            "preferred_window": preferred_window.strip(),
            "work_summary": work_summary.strip(),
        },
        created_by_phone=phone or caller_phone.strip(),
        audit_actor=phone or "caller",
        audit_action="tool.book_estimate_visit",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "message": "Estimate visit request saved for office confirmation.",
    }


def send_customer_sms_link(
    ctx: TLPToolContext,
    *,
    customer_phone: str,
    message_body: str,
    photo_upload_url: str = "",
    actor: str = "system",
) -> dict[str, Any]:
    """Stage an outbound customer SMS/RCS confirmation + photo upload link draft."""
    phone = normalize_phone_e164(customer_phone)
    if not phone:
        return {"ok": False, "error": "invalid_phone"}
    record = ctx.store.create_draft(
        draft_type="sms_outbound",
        payload={
            "to_phone": phone,
            "message_body": message_body.strip(),
            "photo_upload_url": photo_upload_url.strip(),
        },
        created_by_phone=phone,
        audit_actor=actor,
        audit_action="tool.send_customer_sms_link",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def place_customer_callback(
    ctx: TLPToolContext,
    *,
    customer_phone: str,
    customer_name: str,
    purpose: str,
    scheduled_for: str,
    recording_disclosure_required: bool = True,
    actor: str = "office",
) -> dict[str, Any]:
    """Stage an outbound SIP/voice callback draft (never dials automatically without approval)."""
    phone = normalize_phone_e164(customer_phone)
    if not phone:
        return {"ok": False, "error": "invalid_phone"}
    record = ctx.store.create_draft(
        draft_type="outbound_call",
        payload={
            "to_phone": phone,
            "customer_name": customer_name.strip(),
            "purpose": purpose.strip(),
            "scheduled_for": scheduled_for.strip(),
            "ai_disclosure_required": True,
            "recording_disclosure_required": recording_disclosure_required,
        },
        created_by_phone=phone,
        audit_actor=actor,
        audit_action="tool.place_customer_callback",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def log_after_hours_callback(
    ctx: TLPToolContext,
    *,
    caller_phone: str,
    caller_name: str,
    reason: str,
) -> dict[str, Any]:
    """Save an after-hours voicemail/callback task for morning office review."""
    phone = normalize_phone_e164(caller_phone)
    record = ctx.store.create_draft(
        draft_type="callback_task",
        payload={
            "caller_phone": phone or caller_phone.strip(),
            "caller_name": caller_name.strip(),
            "reason": reason.strip(),
            "ai_disclosure_given": True,
            "recording_disclosure_given": True,
        },
        created_by_phone=phone or caller_phone.strip(),
        audit_actor=phone or "caller",
        audit_action="tool.log_after_hours_callback",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


# ── Crew Dispatch, Scheduling & Hours with Toronto Conflict Detection ───────────────────────


def crew_assign_job(
    ctx: TLPToolContext,
    *,
    worker_phone: str,
    job_reference: str,
    work_date: str,
    start_time: str,
    actor: str = "office",
    materials_note: str = "",
) -> dict[str, Any]:
    """Create a crew dispatch assignment draft (who, which job, date, start time)."""
    phone = normalize_phone_e164(worker_phone)
    worker = ctx.store.get_active_worker(phone)
    if worker is None:
        return {"ok": False, "error": "worker_not_found"}
    record = ctx.store.create_draft(
        draft_type="crew_assignment",
        payload={
            "worker_phone": worker.phone_e164,
            "worker_name": worker.name,
            "job_reference": job_reference.strip().upper(),
            "work_date": work_date.strip(),
            "start_time": start_time.strip(),
            "materials_note": materials_note.strip(),
        },
        created_by_phone=worker.phone_e164,
        audit_actor=actor,
        audit_action="tool.crew_assign_job",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def crew_get_schedule(
    assignments: list[dict[str, Any]],
    *,
    work_date: str | None = None,
    worker_phone: str | None = None,
) -> dict[str, Any]:
    """Filter crew schedule records by date and/or worker phone."""
    target_phone = normalize_phone_e164(worker_phone) if worker_phone else ""
    items = []
    for row in assignments:
        if work_date and row.get("work_date") != work_date:
            continue
        if target_phone and normalize_phone_e164(str(row.get("worker_phone", ""))) != target_phone:
            continue
        items.append(row)
    return {"ok": True, "assignments": items}


def list_my_jobs_today(
    ctx: TLPToolContext,
    *,
    worker_phone: str,
    assignments: list[dict[str, Any]],
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Return today's (America/Toronto) assigned jobs for an allowlisted crew member."""
    phone = normalize_phone_e164(worker_phone)
    if ctx.store.get_active_worker(phone) is None:
        return {"ok": False, "error": "unauthorized_worker"}
    current = (now_utc or datetime.now(TORONTO_TZ)).astimezone(TORONTO_TZ)
    today = current.date().isoformat()
    return crew_get_schedule(assignments, work_date=today, worker_phone=phone)


def log_crew_hours_draft(
    store: SurrealStore,
    *,
    worker_phone: str,
    job_reference: str,
    hours_reported: float,
    summary: str,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Log crew hours keyed by (worker, America/Toronto date, job) so duplicates flag conflict_flagged."""
    phone = normalize_phone_e164(worker_phone)
    worker = store.get_active_worker(phone)
    if worker is None:
        return {"ok": False, "error": "unauthorized_worker"}
    if hours_reported < 0 or hours_reported > 24:
        return {"ok": False, "error": "invalid_hours"}
    work_date = (now_utc or datetime.now(TORONTO_TZ)).astimezone(TORONTO_TZ).date().isoformat()
    job_ref = job_reference.strip().upper()
    dedup_key = f"hours:{worker.phone_e164}:{work_date}:{job_ref}"
    record = store.create_draft(
        draft_type="labour_hours",
        payload={
            "worker_phone": worker.phone_e164,
            "worker_name": worker.name,
            "work_date": work_date,
            "job_reference": job_ref,
            "hours_reported": float(hours_reported),
            "summary": summary.strip(),
        },
        created_by_phone=worker.phone_e164,
        dedup_key=dedup_key,
        audit_actor=worker.phone_e164,
        audit_action="tool.log_crew_hours_draft",
    )
    return {
        "ok": True,
        "draft_id": record["draft_id"],
        "state": record["state"],
        "conflict_flagged": record["state"] == "conflict_flagged",
        "work_date": work_date,
    }


# ── Invoicing Status, AR & Waste/Variance Analytics ─────────────────────────────────────────


def invoices_list_status(
    invoices: list[dict[str, Any]],
    *,
    status: str | None = None,
    overdue_only: bool = False,
) -> dict[str, Any]:
    """List invoices filtered by lifecycle state (draft/sent/viewed/partial/paid/overdue)."""
    filtered: list[dict[str, Any]] = []
    for inv in invoices:
        inv_status = str(inv.get("status", "")).lower()
        if status and inv_status != status.strip().lower():
            continue
        if overdue_only and inv_status != "overdue":
            continue
        filtered.append(inv)
    total_balance = round(sum(float(inv.get("balance_due", 0.0)) for inv in filtered), 2)
    return {"ok": True, "invoices": filtered, "total_balance_due": total_balance}


def draft_invoice_reminder(
    ctx: TLPToolContext,
    *,
    invoice_number: str,
    customer_email: str,
    balance_due: float,
    days_overdue: int,
    actor: str = "office",
) -> dict[str, Any]:
    """Stage a polite overdue-invoice reminder draft (requires office approval before sending)."""
    record = ctx.store.create_draft(
        draft_type="invoice_reminder",
        payload={
            "invoice_number": invoice_number.strip(),
            "customer_email": customer_email.strip(),
            "balance_due": round(float(balance_due), 2),
            "days_overdue": int(days_overdue),
        },
        created_by_phone=actor,
        audit_actor=actor,
        audit_action="tool.draft_invoice_reminder",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def reports_analyze_waste_and_variance(
    jobs: list[JobRecordModel],
    actuals_by_job: dict[str, dict[str, float]],
    receipts: list[dict[str, Any]] | None = None,
    invoices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect 6-category budget overruns, duplicate receipts, and overdue AR exposure."""
    categories = (
        "materials",
        "employee_labour",
        "subcontractors",
        "equipment_rentals",
        "disposal_trucking",
        "other_job_expenses",
    )
    alerts: list[dict[str, Any]] = []
    for job in jobs:
        actuals = actuals_by_job.get(job.job_number, {})
        budget_dict = job.budgets.model_dump()
        for cat in categories:
            budgeted = float(budget_dict.get(cat, 0.0))
            spent = float(actuals.get(cat, 0.0))
            if budgeted > 0 and spent > budgeted:
                over = round(spent - budgeted, 2)
                alerts.append(
                    {
                        "type": "budget_overrun",
                        "job_number": job.job_number,
                        "category": cat,
                        "budgeted": budgeted,
                        "actual": spent,
                        "variance": over,
                    }
                )

    seen_receipt_hashes: set[str] = set()
    for rc in receipts or []:
        digest = str(rc.get("image_sha256", "")).strip().lower()
        if not digest:
            continue
        if digest in seen_receipt_hashes:
            alerts.append({"type": "duplicate_receipt", "image_sha256": digest, "vendor": rc.get("vendor", "")})
        seen_receipt_hashes.add(digest)

    overdue_total = round(
        sum(float(inv.get("balance_due", 0.0)) for inv in (invoices or []) if str(inv.get("status", "")).lower() == "overdue"),
        2,
    )
    return {
        "ok": True,
        "alert_count": len(alerts),
        "alerts": alerts,
        "overdue_ar_total": overdue_total,
    }


# ── Customer/Property Photos & Comparative Estimate Document Generator ──────────────────────


def attach_customer_photo(
    store: Store | SurrealStore,
    *,
    customer_name: str,
    service_address: str,
    photo_ref: str,
    uploaded_by: str,
    job_reference: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Attach an inbound or annotated photo to a customer/address file as an auditable record."""
    record = store.create_draft(
        draft_type="annotated_photo",
        payload={
            "customer_name": customer_name.strip(),
            "service_address": service_address.strip(),
            "photo_ref": photo_ref.strip(),
            "job_reference": job_reference.strip().upper(),
            "note": note.strip(),
            "attached_at": utc_now_iso(),
        },
        created_by_phone=normalize_phone_e164(uploaded_by) or uploaded_by,
        audit_actor=normalize_phone_e164(uploaded_by) or uploaded_by,
        audit_action="tool.attach_customer_photo",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def generate_estimate_document(
    ctx: TLPToolContext,
    *,
    customer_name: str,
    service_address: str,
    work_type: str,
    scope_notes: str,
    photo_refs: list[str],
    historical_jobs: list[dict[str, Any]] | None = None,
    actor: str = "office",
) -> dict[str, Any]:
    """Pre-draft a client-facing estimate linked to customer/address photos and historical jobs."""
    wt = work_type.strip().lower()
    comparables = [
        job
        for job in (historical_jobs or [])
        if wt and wt in str(job.get("work_type", "")).lower()
    ]
    avg_price = (
        round(sum(float(j.get("estimate_total", 0.0)) for j in comparables) / len(comparables), 2)
        if comparables
        else None
    )
    payload = {
        "customer_name": customer_name.strip(),
        "service_address": service_address.strip(),
        "work_type": work_type.strip(),
        "scope_notes": scope_notes.strip(),
        "photo_refs": list(photo_refs),
        "comparable_job_ids": [str(j.get("job_number", "")) for j in comparables],
        "suggested_starting_total": avg_price,
        "requires_office_review": True,
    }
    record = ctx.store.create_draft(
        draft_type="estimate_document",
        payload=payload,
        created_by_phone=actor,
        audit_actor=actor,
        audit_action="tool.generate_estimate_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "comparable_count": len(comparables),
        "suggested_starting_total": avg_price,
    }


# ── Role-Specific Daily Briefs (Foreman vs David vs Barbara) ────────────────────────────────


def generate_daily_brief(
    role: Literal["foreman", "david", "barbara"],
    *,
    assignments: list[dict[str, Any]],
    pending_drafts: list[dict[str, Any]],
    invoices: list[dict[str, Any]],
    variance_report: dict[str, Any],
    brief_date: str | None = None,
) -> dict[str, Any]:
    """Produce a role-tailored Daily Brief containing only the metrics relevant to that role."""
    date_str = brief_date or datetime.now(TORONTO_TZ).date().isoformat()
    if role == "foreman":
        missing_hours = [
            a.get("worker_name", a.get("worker_phone", ""))
            for a in assignments
            if not a.get("hours_logged")
        ]
        return {
            "role": "foreman",
            "date": date_str,
            "crew_assignments": assignments,
            "missing_hours": missing_hours,
        }
    if role == "david":
        overdue = invoices_list_status(invoices, overdue_only=True)
        return {
            "role": "david",
            "date": date_str,
            "variance_alerts": variance_report.get("alerts", []),
            "overdue_ar_total": overdue["total_balance_due"],
            "overdue_invoice_count": len(overdue["invoices"]),
        }
    if role == "barbara":
        conflict_count = sum(1 for d in pending_drafts if d.get("state") == "conflict_flagged")
        overdue = invoices_list_status(invoices, overdue_only=True)
        return {
            "role": "barbara",
            "date": date_str,
            "pending_draft_count": len(pending_drafts),
            "conflict_flagged_count": conflict_count,
            "overdue_invoices": overdue["invoices"],
        }
    raise ValueError(f"Unsupported Daily Brief role: {role!r}")


__all__ = [
    "OFFICE_TOOL_BUCKETS",
    "RoutedDispatch",
    "TORONTO_TZ",
    "attach_customer_photo",
    "book_estimate_visit",
    "check_service_area_and_scope",
    "crew_assign_job",
    "crew_get_schedule",
    "draft_invoice_reminder",
    "generate_daily_brief",
    "generate_estimate_document",
    "invoices_list_status",
    "list_my_jobs_today",
    "log_after_hours_callback",
    "log_crew_hours_draft",
    "place_customer_callback",
    "reports_analyze_waste_and_variance",
    "route_with_decision_model",
    "send_customer_sms_link",
]
