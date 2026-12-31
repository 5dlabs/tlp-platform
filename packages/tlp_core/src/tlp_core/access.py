"""Principal resolution and centralized role-based access control for TLP tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from tlp_core.security import normalize_phone_e164

if TYPE_CHECKING:
    from tlp_core.store import Store
    from tlp_core.surreal_store import SurrealStore

Role = Literal["customer", "crew", "mason", "foreman", "office", "owner", "admin"]

ALL_ROLES: frozenset[Role] = frozenset(
    {"customer", "crew", "mason", "foreman", "office", "owner", "admin"}
)
_WORKER_ROLES: frozenset[str] = frozenset(
    {"crew", "mason", "foreman", "office", "owner", "admin"}
)


@dataclass(frozen=True)
class Principal:
    """Trusted caller/operator identity resolved from session or auth token."""

    phone_e164: str
    role: Role


def resolve_principal(
    store: Store | SurrealStore,
    raw_phone: str,
    *,
    admin_phones: frozenset[str] = frozenset(),
) -> Principal | None:
    """Resolve a caller phone into a trusted Principal, or None if blocked."""
    phone = normalize_phone_e164(raw_phone)
    if phone and store.is_blocked(phone):
        return None
    if phone:
        worker = store.get_active_worker(phone)
        if worker is not None:
            raw_role = worker.role.strip().lower()
            role: Role = cast(Role, raw_role) if raw_role in _WORKER_ROLES else "crew"
            return Principal(phone_e164=phone, role=role)
        if phone in admin_phones:
            return Principal(phone_e164=phone, role="admin")
    return Principal(phone_e164=phone, role="customer")


TOOL_ROLES: dict[str, frozenset[Role]] = {
    "check_service_area_and_scope": ALL_ROLES,
    "log_after_hours_callback": ALL_ROLES,
    "list_my_jobs_today": frozenset({"crew", "mason", "foreman"}),
    "log_crew_hours_draft": frozenset({"crew", "mason", "foreman"}),
    "crew_assign_job": frozenset({"foreman", "office", "owner", "admin"}),
    "crew_get_schedule": frozenset({"foreman", "office", "owner", "admin"}),
    "attach_customer_photo": frozenset({"crew", "mason", "foreman", "office", "owner", "admin"}),
    "generate_estimate_document": frozenset({"office", "owner", "admin"}),
    "send_customer_sms_link": frozenset({"office", "owner", "admin"}),
    "place_customer_callback": frozenset({"office", "owner", "admin"}),
    "draft_invoice_reminder": frozenset({"office", "owner", "admin"}),
    "invoices_list_status": frozenset({"office", "owner", "admin"}),
    "propose_customer_email_draft": frozenset({"office", "owner", "admin"}),
    "reports_analyze_waste_and_variance": frozenset({"owner", "admin"}),
    "generate_daily_brief": frozenset({"foreman", "office", "owner", "admin"}),
    # Branded TLP document generators (draft-only)
    "generate_quote_document": frozenset({"office", "owner", "admin"}),
    "generate_contract_document": frozenset({"office", "owner", "admin"}),
    "generate_work_order_document": frozenset({"foreman", "office", "owner", "admin"}),
    "generate_invoice_document": frozenset({"office", "owner", "admin"}),
    "generate_receipt_document": frozenset({"office", "owner", "admin"}),
    "generate_letterhead_document": frozenset({"office", "owner", "admin"}),
    # Christine's operational & executive query tools
    "leads_list_unanswered": frozenset({"office", "owner", "admin"}),
    "quotes_list_stale_and_close_rate": frozenset({"office", "owner", "admin"}),
    "leads_list_seasonal_callbacks": frozenset({"office", "owner", "admin"}),
    "materials_lookup_job_spec": frozenset({"foreman", "office", "owner", "admin"}),
    "dispatch_check_readiness": frozenset({"foreman", "office", "owner", "admin"}),
    "vendors_find_preferred": frozenset({"foreman", "office", "owner", "admin"}),
    "equipment_maintenance_status": frozenset({"foreman", "office", "owner", "admin"}),
    "address_get_dossier": frozenset({"office", "owner", "admin"}),
    "warranty_list_and_log_deficiency": frozenset({"office", "owner", "admin"}),
    "holdbacks_list_status": frozenset({"office", "owner", "admin"}),
    "tax_estimate_net_hst": frozenset({"owner", "admin"}),
}


def require_role(principal: Principal, tool_name: str) -> dict[str, Any] | None:
    """Return a forbidden error dict when principal.role is not permitted for tool_name."""
    allowed = TOOL_ROLES.get(tool_name)
    if allowed is None or principal.role not in allowed:
        return {"ok": False, "error": "forbidden"}
    return None


__all__ = [
    "ALL_ROLES",
    "Principal",
    "Role",
    "TOOL_ROLES",
    "require_role",
    "resolve_principal",
]
