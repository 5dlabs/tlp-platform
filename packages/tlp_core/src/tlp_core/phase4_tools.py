"""Phase 4 domain tools, two-stage Decision Model dispatch, analytics, and role-specific Daily Briefs.

Invariants:
- Zero direct QuickBooks writes, email sends, or live outbound calls: mutating operations produce
  drafts in ``pending_office_review`` (or ``conflict_flagged`` on dedup collisions).
- Every tool (except pure read-only ``check_service_area_and_scope``) takes a trusted ``Principal``
  and enforces ``TOOL_ROLES`` via ``require_role``; caller-controlled phone/actor/role spoofing is
  structurally impossible.
- Customer-facing and foreman outputs never expose internal costs, margins, or AR figures.
- Two-stage Decision Model routing always preserves ``raw_utterance`` verbatim alongside
  role-filtered ``allowed_tools``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from tlp_core.access import Principal, Role, TOOL_ROLES, require_role
from tlp_core.models import CustomerPhotoRecord, JobRecordModel
from tlp_core.security import normalize_phone_e164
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
        "generate_daily_brief",
    ),
    "invoicing": (
        "invoices_list_status",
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
    ),
    "comms": (
        "send_customer_sms_link",
        "place_customer_callback",
    ),
}

_SCHEDULE_ALLOWED_STATES: frozenset[str] = frozenset({"pending_office_review", "approved"})


def address_key(addr: str) -> str:
    """Normalize a street address into a stable lookup key (lowercase, no punctuation, collapsed spaces)."""
    cleaned = re.sub(r"[^a-z0-9\s]", "", addr.lower())
    return " ".join(cleaned.split())


def _audit_actor(principal: Principal) -> str:
    return principal.phone_e164 or principal.role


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
    principal_role: Role,
    confidence_threshold: float = 0.65,
) -> RoutedDispatch:
    """Deterministic local reference implementation of two-stage Decision Model dispatch.

    Hosted ``d1`` / ``google/gemini-decision-1`` swaps the scoring step while keeping this exact
    contract: filter ``allowed_tools`` by ``principal_role``, fail closed to ``escalate`` with
    ``allowed_tools=()``, and always preserve ``raw_utterance`` verbatim.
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
        framing = "Handle crew scheduling or dispatch assignments."
    elif any(k in lower for k in ("call back", "callback", "sms", "text", "after hours")):
        route, conf = "comms", 0.82
        framing = "Stage an outbound SMS/RCS link or callback draft for office approval."
    else:
        route, conf = "escalate", 0.45
        framing = "Intent confidence is low; summarize clearly and escalate to office review."

    flags = {
        "is_urgent": 0.9 if any(k in lower for k in ("leak", "urgent", "emergency", "water")) else 0.1,
        "needs_clarification": 0.8 if len(text.split()) < 3 else 0.15,
        "duplicate_receipt_risk": 0.7 if "duplicate" in lower or "same receipt" in lower else 0.05,
    }

    if route == "escalate" or conf < confidence_threshold:
        return RoutedDispatch(
            route="escalate",
            confidence=conf,
            escalate_to_office=True,
            allowed_tools=(),
            intent_framing="Intent confidence is low; summarize clearly and escalate to office review.",
            raw_utterance=raw_utterance,
            flags=flags,
        )

    allowed = tuple(
        tool_name
        for tool_name in OFFICE_TOOL_BUCKETS[route]
        if principal_role in TOOL_ROLES.get(tool_name, frozenset())
    )
    if not allowed:
        return RoutedDispatch(
            route="escalate",
            confidence=conf,
            escalate_to_office=True,
            allowed_tools=(),
            intent_framing="Caller role is not authorized for this route; summarize and escalate to office.",
            raw_utterance=raw_utterance,
            flags=flags,
        )

    return RoutedDispatch(
        route=route,
        confidence=conf,
        escalate_to_office=False,
        allowed_tools=allowed,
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


def send_customer_sms_link(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    customer_phone: str,
    message_body: str,
    include_photo_upload_link: bool = False,
) -> dict[str, Any]:
    """Stage an outbound customer SMS/RCS confirmation + optional configured photo upload link draft."""
    if err := require_role(principal, "send_customer_sms_link"):
        return err
    phone = normalize_phone_e164(customer_phone)
    if not phone:
        return {"ok": False, "error": "invalid_phone"}
    if ctx.store.is_blocked(phone):
        return {"ok": False, "error": "blocked"}
    photo_url = ""
    if include_photo_upload_link:
        base_url = ctx.photo_upload_base_url.strip()
        if not base_url.startswith("https://"):
            return {"ok": False, "error": "photo_upload_not_configured"}
        photo_url = base_url
    record = ctx.store.create_draft(
        draft_type="sms_outbound",
        payload={
            "to_phone": phone,
            "message_body": message_body.strip(),
            "photo_upload_url": photo_url,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.send_customer_sms_link",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def place_customer_callback(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    customer_phone: str,
    customer_name: str,
    purpose: str,
    scheduled_for: str,
) -> dict[str, Any]:
    """Stage an outbound SIP/voice callback draft (never dials automatically without approval)."""
    if err := require_role(principal, "place_customer_callback"):
        return err
    phone = normalize_phone_e164(customer_phone)
    if not phone:
        return {"ok": False, "error": "invalid_phone"}
    if ctx.store.is_blocked(phone):
        return {"ok": False, "error": "blocked"}
    record = ctx.store.create_draft(
        draft_type="outbound_call",
        payload={
            "to_phone": phone,
            "customer_name": customer_name.strip(),
            "purpose": purpose.strip(),
            "scheduled_for": scheduled_for.strip(),
            "ai_disclosure_required": True,
            "recording_disclosure_required": True,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.place_customer_callback",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def log_after_hours_callback(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    caller_name: str,
    reason: str,
) -> dict[str, Any]:
    """Save an after-hours voicemail/callback task for morning office review."""
    if err := require_role(principal, "log_after_hours_callback"):
        return err
    phone = principal.phone_e164
    if not phone:
        return {"ok": False, "error": "caller_phone_unavailable"}
    if ctx.store.is_blocked(phone):
        return {"ok": False, "error": "blocked"}
    record = ctx.store.create_draft(
        draft_type="callback_task",
        payload={
            "caller_phone": phone,
            "caller_name": caller_name.strip(),
            "reason": reason.strip(),
            "ai_disclosure_required": True,
            "recording_disclosure_required": True,
        },
        created_by_phone=phone,
        audit_actor=_audit_actor(principal),
        audit_action="tool.log_after_hours_callback",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


# ── Crew Dispatch, Scheduling & Hours with Toronto Conflict Detection ───────────────────────


def crew_assign_job(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    worker_phone: str,
    job_reference: str,
    work_date: str,
    start_time: str,
    materials_note: str = "",
) -> dict[str, Any]:
    """Create a crew dispatch assignment draft (who, which job, date, start time)."""
    if err := require_role(principal, "crew_assign_job"):
        return err
    job_ref = job_reference.strip().upper()
    clean_date = work_date.strip()
    if not job_ref:
        return {"ok": False, "error": "invalid_input"}
    try:
        date.fromisoformat(clean_date)
    except ValueError:
        return {"ok": False, "error": "invalid_input"}
    phone = normalize_phone_e164(worker_phone)
    worker = ctx.store.get_active_worker(phone)
    if worker is None:
        return {"ok": False, "error": "worker_not_found"}
    record = ctx.store.create_draft(
        draft_type="crew_assignment",
        payload={
            "worker_phone": worker.phone_e164,
            "worker_name": worker.name,
            "job_reference": job_ref,
            "work_date": clean_date,
            "start_time": start_time.strip(),
            "materials_note": materials_note.strip(),
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.crew_assign_job",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def _query_schedule(
    ctx: TLPToolContext,
    *,
    work_date: str | None = None,
    worker_phone: str | None = None,
) -> dict[str, Any]:
    """Store-backed schedule query returning strictly allowlisted non-financial assignment fields."""
    if worker_phone is not None:
        target_phone = normalize_phone_e164(worker_phone)
        if not target_phone:
            return {"ok": True, "assignments": []}
    else:
        target_phone = ""

    drafts = ctx.store.list_drafts(draft_type="crew_assignment", limit=500)
    items: list[dict[str, Any]] = []
    for record in drafts:
        state = str(_draft_attr(record, "state"))
        if state not in _SCHEDULE_ALLOWED_STATES:
            continue
        payload = _draft_attr(record, "payload") or {}
        row_date = str(payload.get("work_date", ""))
        row_phone = normalize_phone_e164(str(payload.get("worker_phone", "")))
        if work_date and row_date != work_date:
            continue
        if target_phone and row_phone != target_phone:
            continue
        items.append(
            {
                "worker_name": str(payload.get("worker_name", "")),
                "worker_phone": row_phone,
                "job_reference": str(payload.get("job_reference", "")),
                "work_date": row_date,
                "start_time": str(payload.get("start_time", "")),
                "materials_note": str(payload.get("materials_note", "")),
                "confirmed": state == "approved",
                "draft_id": str(_draft_attr(record, "draft_id")),
            }
        )
    return {"ok": True, "assignments": items}


def crew_get_schedule(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    work_date: str | None = None,
    worker_phone: str | None = None,
) -> dict[str, Any]:
    """Read store-backed crew assignments filtered by date and/or worker phone."""
    if err := require_role(principal, "crew_get_schedule"):
        return err
    return _query_schedule(ctx, work_date=work_date, worker_phone=worker_phone)


def list_my_jobs_today(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Return today's (America/Toronto) assigned jobs for the authenticated crew member."""
    if err := require_role(principal, "list_my_jobs_today"):
        return err
    current = (now_utc or datetime.now(TORONTO_TZ)).astimezone(TORONTO_TZ)
    today = current.date().isoformat()
    return _query_schedule(ctx, work_date=today, worker_phone=principal.phone_e164)


def log_crew_hours_draft(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    job_reference: str,
    hours_reported: float,
    summary: str,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Log crew hours keyed by (worker, America/Toronto date, job) so duplicates flag conflict_flagged."""
    if err := require_role(principal, "log_crew_hours_draft"):
        return err
    if not isinstance(ctx.store, SurrealStore):
        return {"ok": False, "error": "surreal_store_required"}
    job_ref = job_reference.strip().upper()
    if not job_ref:
        return {"ok": False, "error": "invalid_input"}
    if not math.isfinite(hours_reported) or hours_reported < 0 or hours_reported > 24:
        return {"ok": False, "error": "invalid_hours"}
    worker = ctx.store.get_active_worker(principal.phone_e164)
    if worker is None:
        return {"ok": False, "error": "unauthorized_worker"}
    work_date = (now_utc or datetime.now(TORONTO_TZ)).astimezone(TORONTO_TZ).date().isoformat()
    dedup_key = f"hours:{worker.phone_e164}:{work_date}:{job_ref}"
    record = ctx.store.create_draft(
        draft_type="labour_hours",
        payload={
            "worker_phone": worker.phone_e164,
            "worker_name": worker.name,
            "work_date": work_date,
            "job_reference": job_ref,
            "hours_reported": float(hours_reported),
            "summary": summary.strip(),
        },
        created_by_phone=principal.phone_e164,
        dedup_key=dedup_key,
        audit_actor=_audit_actor(principal),
        audit_action="tool.log_crew_hours_draft",
    )
    state = _draft_attr(record, "state")
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": state,
        "conflict_flagged": state == "conflict_flagged",
        "work_date": work_date,
    }


# ── Invoicing Status, AR & Waste/Variance Analytics ─────────────────────────────────────────


def _filter_invoices(
    invoices: list[dict[str, Any]],
    *,
    status: str | None = None,
    overdue_only: bool = False,
) -> dict[str, Any]:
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


def invoices_list_status(
    *,
    principal: Principal,
    invoices: list[dict[str, Any]],
    status: str | None = None,
    overdue_only: bool = False,
) -> dict[str, Any]:
    """List invoices filtered by lifecycle state (office/owner/admin only)."""
    if err := require_role(principal, "invoices_list_status"):
        return err
    return _filter_invoices(invoices, status=status, overdue_only=overdue_only)


def draft_invoice_reminder(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    invoice_number: str,
    customer_email: str,
    balance_due: float,
    days_overdue: int,
) -> dict[str, Any]:
    """Stage a polite overdue-invoice reminder draft (requires office approval before sending)."""
    if err := require_role(principal, "draft_invoice_reminder"):
        return err
    record = ctx.store.create_draft(
        draft_type="invoice_reminder",
        payload={
            "invoice_number": invoice_number.strip(),
            "customer_email": customer_email.strip(),
            "balance_due": round(float(balance_due), 2),
            "days_overdue": int(days_overdue),
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.draft_invoice_reminder",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def reports_analyze_waste_and_variance(
    *,
    principal: Principal,
    jobs: list[JobRecordModel],
    actuals_by_job: dict[str, dict[str, float]],
    receipts: list[dict[str, Any]] | None = None,
    invoices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect 6-category budget overruns, duplicate receipts, and overdue AR exposure (owner/admin only)."""
    if err := require_role(principal, "reports_analyze_waste_and_variance"):
        return err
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
        sum(
            float(inv.get("balance_due", 0.0))
            for inv in (invoices or [])
            if str(inv.get("status", "")).lower() == "overdue"
        ),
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
    ctx: TLPToolContext,
    *,
    principal: Principal,
    customer_name: str,
    service_address: str,
    photo_ref: str,
    job_reference: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Attach an inbound or annotated photo to a customer/address file keyed by normalized address."""
    if err := require_role(principal, "attach_customer_photo"):
        return err
    key = address_key(service_address)
    if not key:
        return {"ok": False, "error": "invalid_input"}
    photo_model = CustomerPhotoRecord(
        customer_name=customer_name.strip(),
        service_address=service_address.strip(),
        address_key=key,
        photo_ref=photo_ref.strip(),
        job_reference=job_reference.strip().upper(),
        note=note.strip(),
    )
    record = ctx.store.create_draft(
        draft_type="customer_photo",
        payload=photo_model.model_dump(),
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.attach_customer_photo",
    )
    return {"ok": True, "draft_id": _draft_attr(record, "draft_id"), "state": _draft_attr(record, "state")}


def generate_estimate_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    customer_name: str,
    service_address: str,
    work_type: str,
    scope_notes: str,
    historical_jobs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pre-draft a client-facing estimate linked to stored address photos and valid historical jobs."""
    if err := require_role(principal, "generate_estimate_document"):
        return err
    target_key = address_key(service_address)
    stored_photos = ctx.store.list_drafts(draft_type="customer_photo", limit=500)
    resolved_photo_refs: list[str] = []
    for rec in stored_photos:
        payload = _draft_attr(rec, "payload") or {}
        if payload.get("address_key") == target_key and payload.get("photo_ref"):
            resolved_photo_refs.append(str(payload["photo_ref"]))

    wt = work_type.strip().lower()
    comparables: list[tuple[str, float]] = []
    for job in historical_jobs or []:
        if not (wt and wt in str(job.get("work_type", "")).lower()):
            continue
        raw_total = job.get("estimate_total")
        if raw_total is None:
            continue
        try:
            total = float(raw_total)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(total) or total <= 0.0:
            continue
        comparables.append((str(job.get("job_number", "")), total))

    avg_price = (
        round(sum(total for _, total in comparables) / len(comparables), 2)
        if comparables
        else None
    )
    payload = {
        "customer_name": customer_name.strip(),
        "service_address": service_address.strip(),
        "address_key": target_key,
        "work_type": work_type.strip(),
        "scope_notes": scope_notes.strip(),
        "photo_refs": resolved_photo_refs,
        "comparable_job_ids": [job_id for job_id, _ in comparables],
        "suggested_starting_total": avg_price,
        "requires_office_review": True,
    }
    record = ctx.store.create_draft(
        draft_type="estimate_document",
        payload=payload,
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_estimate_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "photo_count": len(resolved_photo_refs),
        "comparable_count": len(comparables),
        "suggested_starting_total": avg_price,
    }


# ── Role-Specific Daily Briefs (Foreman vs David vs Barbara) ────────────────────────────────


def generate_daily_brief(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    invoices: list[dict[str, Any]] | None = None,
    variance_report: dict[str, Any] | None = None,
    brief_date: str | None = None,
) -> dict[str, Any]:
    """Produce a store-backed Daily Brief strictly scoped to ``principal.role``."""
    if err := require_role(principal, "generate_daily_brief"):
        return err
    date_str = brief_date or datetime.now(TORONTO_TZ).date().isoformat()

    if principal.role == "foreman":
        assignments = _query_schedule(ctx, work_date=date_str)["assignments"]
        hours_drafts = ctx.store.list_drafts(draft_type="labour_hours", limit=500)
        logged_phones = {
            normalize_phone_e164(str((_draft_attr(d, "payload") or {}).get("worker_phone", "")))
            for d in hours_drafts
            if str((_draft_attr(d, "payload") or {}).get("work_date", "")) == date_str
        }
        missing_hours = [
            a["worker_name"] or a["worker_phone"]
            for a in assignments
            if a["worker_phone"] not in logged_phones
        ]
        return {
            "ok": True,
            "role": "foreman",
            "date": date_str,
            "crew_assignments": assignments,
            "missing_hours": missing_hours,
        }

    if principal.role == "office":
        pending = ctx.store.list_drafts(state="pending_office_review", limit=500)
        conflicts = ctx.store.list_drafts(state="conflict_flagged", limit=500)
        if invoices is None:
            overdue_invoices: list[dict[str, Any]] = []
            financials_source = "unavailable_until_qbo_connected"
        else:
            overdue_invoices = _filter_invoices(invoices, overdue_only=True)["invoices"]
            financials_source = "provided"
        return {
            "ok": True,
            "role": "barbara",
            "date": date_str,
            "pending_draft_count": len(pending) + len(conflicts),
            "conflict_flagged_count": len(conflicts),
            "overdue_invoices": overdue_invoices,
            "financials_source": financials_source,
        }

    # owner / admin -> David executive brief
    if invoices is None and variance_report is None:
        return {
            "ok": True,
            "role": "david",
            "date": date_str,
            "variance_alerts": [],
            "overdue_ar_total": 0.0,
            "overdue_invoice_count": 0,
            "financials_source": "unavailable_until_qbo_connected",
        }
    overdue = _filter_invoices(invoices or [], overdue_only=True)
    alerts = list((variance_report or {}).get("alerts", []))
    source = "unavailable_until_qbo_connected" if (invoices is None or variance_report is None) else "provided"
    return {
        "ok": True,
        "role": "david",
        "date": date_str,
        "variance_alerts": alerts,
        "overdue_ar_total": overdue["total_balance_due"],
        "overdue_invoice_count": len(overdue["invoices"]),
        "financials_source": source,
    }


__all__ = [
    "OFFICE_TOOL_BUCKETS",
    "RoutedDispatch",
    "TORONTO_TZ",
    "address_key",
    "attach_customer_photo",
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
