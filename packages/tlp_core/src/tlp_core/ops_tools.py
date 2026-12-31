"""Christine's operational, pipeline, dispatch, site-history, warranty, and CRA HST query tools.

All tools take a trusted ``Principal`` and enforce ``TOOL_ROLES`` via ``require_role``.
Store-backed mutations (``warranty_list_and_log_deficiency``) remain strictly draft-only
(``pending_office_review``) with full audit logging.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any

from tlp_core.access import Principal, require_role
from tlp_core.phase4_tools import _audit_actor, address_key
from tlp_core.tools import TLPToolContext, _draft_attr

_DOSSIER_DRAFT_TYPES: frozenset[str] = frozenset(
    {
        "quote_request",
        "customer_photo",
        "estimate_document",
        "quote_document",
        "contract_document",
        "work_order",
        "invoice_document",
        "receipt_document",
        "deficiency_record",
    }
)


def _parse_iso_datetime(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _parse_iso_date(value: str | date | datetime | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _draft_payload(record: Any) -> dict[str, Any]:
    if isinstance(record, dict):
        payload = record.get("payload")
        return payload if isinstance(payload, dict) else {}
    payload = getattr(record, "payload", None)
    return payload if isinstance(payload, dict) else {}


# ── 1. Pipeline & Lead Management ───────────────────────────────────────────────────────────


def leads_list_unanswered(
    *,
    principal: Principal,
    leads: list[dict[str, Any]],
    since_hours: float = 24.0,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """List leads that have not received a first response within ``since_hours``."""
    if err := require_role(principal, "leads_list_unanswered"):
        return err
    now = _parse_iso_datetime(now_utc) or datetime.now(timezone.utc)
    threshold_hours = max(0.0, float(since_hours))
    unanswered: list[dict[str, Any]] = []
    for lead in leads:
        if lead.get("responded") or lead.get("first_response_at"):
            continue
        status = str(lead.get("status", "new")).strip().lower()
        if status in {"closed", "closed_no_go", "won", "lost"}:
            continue
        received_at = _parse_iso_datetime(lead.get("received_at"))
        if received_at is None:
            continue
        age_hours = round((now - received_at).total_seconds() / 3600.0, 2)
        if age_hours >= threshold_hours:
            unanswered.append(
                {
                    "lead_id": str(lead.get("lead_id", "")),
                    "customer_name": str(lead.get("customer_name", "")),
                    "service_address": str(lead.get("service_address", "")),
                    "source": str(lead.get("source", "")),
                    "estimator": str(lead.get("estimator", "")),
                    "age_hours": age_hours,
                }
            )
    unanswered.sort(key=lambda item: item["age_hours"], reverse=True)
    return {
        "ok": True,
        "since_hours": threshold_hours,
        "count": len(unanswered),
        "unanswered_leads": unanswered,
    }


def quotes_list_stale_and_close_rate(
    *,
    principal: Principal,
    quotes: list[dict[str, Any]],
    older_than_days: int = 7,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Return open quotes older than ``older_than_days`` plus overall & per-estimator close rates."""
    if err := require_role(principal, "quotes_list_stale_and_close_rate"):
        return err
    now = _parse_iso_datetime(now_utc) or datetime.now(timezone.utc)
    cutoff_days = max(0, int(older_than_days))

    stale: list[dict[str, Any]] = []
    estimator_counts: dict[str, dict[str, int]] = {}
    total_decided = 0
    total_won = 0

    for q in quotes:
        status = str(q.get("status", "open")).strip().lower()
        estimator = str(q.get("estimator", "Unassigned")).strip() or "Unassigned"
        bucket = estimator_counts.setdefault(estimator, {"won": 0, "lost": 0, "open": 0})
        if status in {"won", "accepted", "contract_signed"}:
            bucket["won"] += 1
            total_won += 1
            total_decided += 1
        elif status in {"lost", "declined", "closed_no_go"}:
            bucket["lost"] += 1
            total_decided += 1
        else:
            bucket["open"] += 1
            sent_at = _parse_iso_datetime(q.get("sent_at"))
            if sent_at is not None:
                age_days = (now - sent_at).days
                if age_days >= cutoff_days:
                    stale.append(
                        {
                            "quote_id": str(q.get("quote_id", "")),
                            "customer_name": str(q.get("customer_name", "")),
                            "service_address": str(q.get("service_address", "")),
                            "estimator": estimator,
                            "age_days": age_days,
                            "amount": round(float(q.get("amount", 0.0)), 2),
                            "follow_up_count": int(q.get("follow_up_count", 0)),
                        }
                    )

    stale.sort(key=lambda item: item["age_days"], reverse=True)
    by_estimator: dict[str, dict[str, Any]] = {}
    for estimator, counts in sorted(estimator_counts.items()):
        decided = counts["won"] + counts["lost"]
        rate = round((counts["won"] / decided) * 100.0, 1) if decided > 0 else 0.0
        by_estimator[estimator] = {
            "won": counts["won"],
            "lost": counts["lost"],
            "open": counts["open"],
            "close_rate_pct": rate,
        }

    overall_rate = round((total_won / total_decided) * 100.0, 1) if total_decided > 0 else 0.0
    return {
        "ok": True,
        "older_than_days": cutoff_days,
        "stale_count": len(stale),
        "stale_quotes": stale,
        "overall_close_rate_pct": overall_rate,
        "by_estimator": by_estimator,
    }


def leads_list_seasonal_callbacks(
    *,
    principal: Principal,
    leads: list[dict[str, Any]],
    target_date: str | date | None = None,
) -> dict[str, Any]:
    """List seasonal/deferred leads whose callback date is due on or before ``target_date``."""
    if err := require_role(principal, "leads_list_seasonal_callbacks"):
        return err
    today = _parse_iso_date(target_date) or datetime.now(timezone.utc).date()
    due: list[dict[str, Any]] = []
    for lead in leads:
        cb_date = _parse_iso_date(lead.get("callback_date"))
        if cb_date is None or cb_date > today:
            continue
        status = str(lead.get("status", "deferred")).strip().lower()
        if status in {"won", "lost", "closed_no_go", "completed"}:
            continue
        due.append(
            {
                "lead_id": str(lead.get("lead_id", "")),
                "customer_name": str(lead.get("customer_name", "")),
                "service_address": str(lead.get("service_address", "")),
                "callback_date": cb_date.isoformat(),
                "reason": str(lead.get("reason", "seasonal_callback")),
            }
        )
    due.sort(key=lambda item: item["callback_date"])
    return {"ok": True, "as_of": today.isoformat(), "count": len(due), "callbacks": due}


# ── 2. Materials, Dispatch Readiness, Vendors, Equipment ────────────────────────────────────


def materials_lookup_job_spec(
    *,
    principal: Principal,
    job_specs: list[dict[str, Any]],
    query: str,
    yard_stock: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Lookup stone/brick/colour/mortar specs for a job or address and cross-check yard stock."""
    if err := require_role(principal, "materials_lookup_job_spec"):
        return err
    needle = query.strip().lower()
    if not needle:
        return {"ok": False, "error": "empty_query"}
    needle_addr = address_key(query)
    stock = {k.strip().lower(): float(v) for k, v in (yard_stock or {}).items()}
    matches: list[dict[str, Any]] = []

    for spec in job_specs:
        haystack = " ".join(
            [
                str(spec.get("job_number", "")),
                str(spec.get("service_address", "")),
                str(spec.get("stone_type", "")),
                str(spec.get("colour", "")),
                str(spec.get("mortar_spec", "")),
            ]
        ).lower()
        addr_match = bool(needle_addr) and needle_addr in address_key(
            str(spec.get("service_address", ""))
        )
        if needle not in haystack and not addr_match:
            continue
        material_key = str(spec.get("material_sku") or spec.get("stone_type") or "").strip().lower()
        qty_on_hand = stock.get(material_key) if material_key else None
        matches.append(
            {
                "job_number": str(spec.get("job_number", "")),
                "service_address": str(spec.get("service_address", "")),
                "stone_type": str(spec.get("stone_type", "")),
                "colour": str(spec.get("colour", "")),
                "mortar_spec": str(spec.get("mortar_spec", "")),
                "yard_stock_qty": qty_on_hand,
            }
        )
    return {"ok": True, "query": query.strip(), "count": len(matches), "matches": matches}


def dispatch_check_readiness(
    *,
    principal: Principal,
    upcoming_jobs: list[dict[str, Any]],
    within_hours: int = 72,
) -> dict[str, Any]:
    """Audit upcoming jobs for 72h pre-dispatch gates (contract, deposit, materials, bin, sub)."""
    if err := require_role(principal, "dispatch_check_readiness"):
        return err
    horizon = max(1, int(within_hours))
    gate_keys = (
        "contract_signed",
        "deposit_received",
        "materials_confirmed",
        "bin_confirmed",
        "subcontractor_assigned",
    )
    ready: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    for job in upcoming_jobs:
        hours_until = job.get("hours_until_start")
        if hours_until is not None and float(hours_until) > horizon:
            continue
        missing = [gate for gate in gate_keys if not bool(job.get(gate, False))]
        entry = {
            "job_number": str(job.get("job_number", "")),
            "service_address": str(job.get("service_address", "")),
            "start_date": str(job.get("start_date", "")),
            "missing_gates": missing,
        }
        if missing:
            blocked.append(entry)
        else:
            ready.append(entry)

    return {
        "ok": True,
        "within_hours": horizon,
        "ready_count": len(ready),
        "blocked_count": len(blocked),
        "ready_jobs": ready,
        "blocked_jobs": blocked,
    }


def vendors_find_preferred(
    *,
    principal: Principal,
    vendors: list[dict[str, Any]],
    trade: str,
    area: str = "",
) -> dict[str, Any]:
    """Find preferred suppliers/subcontractors by trade and GTA area (e.g. Mississauga, Richmond Hill)."""
    if err := require_role(principal, "vendors_find_preferred"):
        return err
    trade_q = trade.strip().lower()
    area_q = area.strip().lower()
    if not trade_q:
        return {"ok": False, "error": "empty_trade"}

    matched: list[dict[str, Any]] = []
    for v in vendors:
        v_trade = str(v.get("trade", "")).strip().lower()
        if trade_q not in v_trade:
            continue
        areas = [str(a).strip().lower() for a in (v.get("areas") or [])]
        area_str = str(v.get("area", "")).strip().lower()
        if area_q and area_q not in area_str and not any(area_q in a for a in areas):
            continue
        matched.append(
            {
                "name": str(v.get("name", "")),
                "trade": str(v.get("trade", "")),
                "area": str(v.get("area", "")),
                "phone": str(v.get("phone", "")),
                "preferred": bool(v.get("preferred", False)),
            }
        )
    matched.sort(key=lambda item: (not item["preferred"], item["name"].lower()))
    return {
        "ok": True,
        "trade": trade.strip(),
        "area": area.strip(),
        "count": len(matched),
        "vendors": matched,
    }


def equipment_maintenance_status(
    *,
    principal: Principal,
    equipment: list[dict[str, Any]],
    due_within_days: int = 14,
    today: str | date | None = None,
) -> dict[str, Any]:
    """Report saws, trucks, and scaffolding overdue or due for maintenance within ``due_within_days``."""
    if err := require_role(principal, "equipment_maintenance_status"):
        return err
    ref_day = _parse_iso_date(today) or datetime.now(timezone.utc).date()
    window = max(0, int(due_within_days))
    overdue: list[dict[str, Any]] = []
    due_soon: list[dict[str, Any]] = []

    for item in equipment:
        next_due = _parse_iso_date(item.get("next_service_due"))
        if next_due is None:
            continue
        delta_days = (next_due - ref_day).days
        summary = {
            "asset_id": str(item.get("asset_id", "")),
            "name": str(item.get("name", "")),
            "next_service_due": next_due.isoformat(),
            "days_until_due": delta_days,
        }
        if delta_days < 0:
            overdue.append(summary)
        elif delta_days <= window:
            due_soon.append(summary)

    overdue.sort(key=lambda x: x["days_until_due"])
    due_soon.sort(key=lambda x: x["days_until_due"])
    return {
        "ok": True,
        "as_of": ref_day.isoformat(),
        "overdue_count": len(overdue),
        "due_soon_count": len(due_soon),
        "overdue": overdue,
        "due_soon": due_soon,
    }


# ── 3. Per-Address Dossier & Warranty Deficiencies (Store-backed) ───────────────────────────


def address_get_dossier(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    service_address: str,
) -> dict[str, Any]:
    """Assemble a chronological per-address dossier across quotes, photos, contracts, WOs, invoices, receipts, and deficiencies."""
    if err := require_role(principal, "address_get_dossier"):
        return err
    target_key = address_key(service_address)
    if not target_key:
        return {"ok": False, "error": "invalid_address"}

    drafts = ctx.store.list_drafts(limit=500)
    matched: list[dict[str, Any]] = []
    for record in drafts:
        dtype = str(_draft_attr(record, "draft_type"))
        if dtype not in _DOSSIER_DRAFT_TYPES:
            continue
        payload = _draft_payload(record)
        rec_key = str(payload.get("address_key") or address_key(str(payload.get("service_address", ""))))
        if rec_key != target_key:
            continue
        matched.append(
            {
                "draft_id": str(_draft_attr(record, "draft_id")),
                "draft_type": dtype,
                "state": str(_draft_attr(record, "state")),
                "created_at": str(_draft_attr(record, "created_at")),
                "summary": str(
                    payload.get("work_summary")
                    or payload.get("description")
                    or payload.get("project_summary")
                    or payload.get("subject")
                    or dtype
                ),
            }
        )
    return {
        "ok": True,
        "service_address": service_address.strip(),
        "address_key": target_key,
        "record_count": len(matched),
        "records": matched,
    }


def warranty_list_and_log_deficiency(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    job_number: str = "",
    description: str = "",
    deficiency_cost: float = 0.0,
    service_address: str = "",
    list_only: bool = False,
) -> dict[str, Any]:
    """Log a new warranty/deficiency draft or list existing deficiency records with total cost."""
    if err := require_role(principal, "warranty_list_and_log_deficiency"):
        return err

    created_id: str | None = None
    if not list_only:
        if not description.strip():
            return {"ok": False, "error": "description_required"}
        if not math.isfinite(deficiency_cost) or deficiency_cost < 0:
            return {"ok": False, "error": "invalid_deficiency_cost"}
        cost_rounded = round(float(deficiency_cost), 2)
        record = ctx.store.create_draft(
            draft_type="deficiency_record",
            payload={
                "job_number": job_number.strip(),
                "service_address": service_address.strip(),
                "address_key": address_key(service_address) if service_address.strip() else "",
                "description": description.strip(),
                "deficiency_cost": cost_rounded,
            },
            created_by_phone=principal.phone_e164,
            audit_actor=_audit_actor(principal),
            audit_action="tool.warranty_log_deficiency",
        )
        created_id = str(_draft_attr(record, "draft_id"))

    deficiencies: list[dict[str, Any]] = []
    total_cost = 0.0
    for rec in ctx.store.list_drafts(draft_type="deficiency_record", limit=500):
        payload = _draft_payload(rec)
        cost = round(float(payload.get("deficiency_cost", 0.0)), 2)
        total_cost += cost
        deficiencies.append(
            {
                "draft_id": str(_draft_attr(rec, "draft_id")),
                "state": str(_draft_attr(rec, "state")),
                "job_number": str(payload.get("job_number", "")),
                "service_address": str(payload.get("service_address", "")),
                "description": str(payload.get("description", "")),
                "deficiency_cost": cost,
            }
        )

    return {
        "ok": True,
        "created_draft_id": created_id,
        "count": len(deficiencies),
        "total_deficiency_cost": round(total_cost, 2),
        "deficiencies": deficiencies,
    }


# ── 4. Holdbacks & CRA Net HST ──────────────────────────────────────────────────────────────


def holdbacks_list_status(
    *,
    principal: Principal,
    holdbacks: list[dict[str, Any]],
    today: str | date | None = None,
) -> dict[str, Any]:
    """Summarize construction holdbacks, total held dollars, and upcoming or overdue releases."""
    if err := require_role(principal, "holdbacks_list_status"):
        return err
    ref_day = _parse_iso_date(today) or datetime.now(timezone.utc).date()
    active: list[dict[str, Any]] = []
    releasable_now: list[dict[str, Any]] = []
    total_held = 0.0

    for hb in holdbacks:
        if str(hb.get("status", "held")).strip().lower() == "released":
            continue
        amount = round(float(hb.get("amount", 0.0)), 2)
        release_date = _parse_iso_date(hb.get("release_date"))
        days_until = (release_date - ref_day).days if release_date else None
        total_held += amount
        entry = {
            "job_number": str(hb.get("job_number", "")),
            "customer_name": str(hb.get("customer_name", "")),
            "amount": amount,
            "release_date": release_date.isoformat() if release_date else "",
            "days_until_release": days_until,
        }
        active.append(entry)
        if days_until is not None and days_until <= 0:
            releasable_now.append(entry)

    active.sort(key=lambda x: x["release_date"] or "9999-12-31")
    return {
        "ok": True,
        "as_of": ref_day.isoformat(),
        "active_count": len(active),
        "total_held": round(total_held, 2),
        "releasable_now_count": len(releasable_now),
        "releasable_now": releasable_now,
        "holdbacks": active,
    }


def tax_estimate_net_hst(
    *,
    principal: Principal,
    hst_collected: float,
    input_tax_credits: float,
) -> dict[str, Any]:
    """Owner/admin-only deterministic CRA Net HST estimate (HST collected minus ITCs)."""
    if err := require_role(principal, "tax_estimate_net_hst"):
        return err
    if not (math.isfinite(hst_collected) and math.isfinite(input_tax_credits)):
        return {"ok": False, "error": "invalid_amount"}
    if hst_collected < 0 or input_tax_credits < 0:
        return {"ok": False, "error": "invalid_amount"}
    collected = round(float(hst_collected), 2)
    itc = round(float(input_tax_credits), 2)
    net_owing = round(collected - itc, 2)
    return {
        "ok": True,
        "hst_collected": collected,
        "input_tax_credits": itc,
        "net_hst_owing": net_owing,
        "refund_expected": net_owing < 0,
    }


__all__ = [
    "address_get_dossier",
    "dispatch_check_readiness",
    "equipment_maintenance_status",
    "holdbacks_list_status",
    "leads_list_seasonal_callbacks",
    "leads_list_unanswered",
    "materials_lookup_job_spec",
    "quotes_list_stale_and_close_rate",
    "tax_estimate_net_hst",
    "vendors_find_preferred",
    "warranty_list_and_log_deficiency",
]
