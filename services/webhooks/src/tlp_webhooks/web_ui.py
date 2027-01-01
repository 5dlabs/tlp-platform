"""Server-rendered, iPad- and mobile-friendly TLP Office Web App (APIRouter at /app)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from html import escape
import json
from typing import Any, Literal, cast

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse

from tlp_core.access import Principal, Role
from tlp_core.documents import (
    TLP_COMPANY_NAME,
    generate_quote_document,
    generate_work_order_document,
)
from tlp_core.ops_tools import address_get_dossier
from tlp_core.phase4_tools import generate_daily_brief
from tlp_core.security import sign_oauth_state, verify_oauth_state
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_webhooks.auth import (
    OFFICE_DECISION_ROLES,
    SESSION_COOKIE_NAME,
    SessionUser,
    WEB_UI_ROLES,
    build_google_auth_url,
    clear_session_cookie,
    create_dev_preview_session,
    create_session_token,
    exchange_google_code,
    is_https_request,
    resolve_workspace_role,
    set_session_cookie,
    verify_csrf_token,
    verify_session_token,
)
from tlp_webhooks.pdf_export import render_pdf_bytes, wrap_print_html

GoogleExchangeFn = Callable[[str, str], Awaitable[dict[str, Any]]]

DOCUMENT_DRAFT_TYPES: frozenset[str] = frozenset(
    {
        "quote_document",
        "contract_document",
        "work_order",
        "invoice_document",
        "receipt_document",
        "letterhead_document",
        "estimate_document",
    }
)

JOB_BUDGET_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("materials", "Materials"),
    ("employee_labour", "Employee Labour"),
    ("subcontractors", "Subcontractors"),
    ("equipment_rentals", "Equipment Rentals"),
    ("disposal_trucking", "Disposal & Trucking"),
    ("other_job_expenses", "Other Job Expenses"),
)

_APP_CSS = """
:root {
  --tlp-brick: #8b2e24;
  --tlp-brick-dark: #6d221a;
  --tlp-slate: #1e242b;
  --tlp-stone: #f6f4f0;
  --tlp-surface: #ffffff;
  --tlp-border: #dfd9d0;
  --tlp-muted: #5b6570;
  --tlp-ok: #1b6b3a;
  --tlp-warn: #9a5b00;
  --tlp-danger: #a61c1c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--tlp-stone);
  color: var(--tlp-slate);
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.topbar {
  background: var(--tlp-slate);
  color: #fff;
  border-bottom: 3px solid var(--tlp-brick);
  padding: 0.75rem 1rem;
}
.topbar-inner {
  max-width: 1120px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.brand {
  font-weight: 700;
  font-size: 1.05rem;
  color: #fff;
  text-decoration: none;
  letter-spacing: 0.01em;
}
.nav {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  align-items: center;
}
.nav a {
  color: #e6e2dc;
  text-decoration: none;
  padding: 0.45rem 0.75rem;
  border-radius: 6px;
  font-size: 0.92rem;
  min-height: 40px;
  display: inline-flex;
  align-items: center;
}
.nav a:hover, .nav a.active {
  background: rgba(255, 255, 255, 0.14);
  color: #fff;
}
.user-bar {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-size: 0.85rem;
  color: #d7d2ca;
}
.container {
  max-width: 1120px;
  margin: 0 auto;
  padding: 1.25rem 1rem 2.5rem;
}
h1 { margin: 0 0 0.75rem; font-size: 1.5rem; }
h2 { margin: 0 0 0.65rem; font-size: 1.15rem; }
h3 { margin: 0 0 0.45rem; font-size: 1rem; }
.subtitle { color: var(--tlp-muted); margin: 0 0 1.25rem; font-size: 0.95rem; }
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 1rem;
  margin-bottom: 1.25rem;
}
.card {
  background: var(--tlp-surface);
  border: 1px solid var(--tlp-border);
  border-radius: 10px;
  padding: 1rem 1.1rem;
  margin-bottom: 1rem;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.kpi-value {
  font-size: 2rem;
  font-weight: 700;
  color: var(--tlp-brick);
  line-height: 1.1;
}
.kpi-label {
  font-size: 0.85rem;
  color: var(--tlp-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-top: 0.25rem;
}
.badge {
  display: inline-block;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: #ece8e1;
  color: var(--tlp-slate);
}
.badge-pending { background: #fff3d6; color: var(--tlp-warn); }
.badge-conflict { background: #fde2e2; color: var(--tlp-danger); }
.badge-approved { background: #dff5e6; color: var(--tlp-ok); }
.badge-rejected { background: #ece8e1; color: var(--tlp-muted); }
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 44px;
  padding: 0.55rem 1rem;
  border-radius: 8px;
  border: 1px solid transparent;
  font-size: 0.94rem;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
}
.btn-primary { background: var(--tlp-brick); color: #fff; }
.btn-primary:hover { background: var(--tlp-brick-dark); }
.btn-approve { background: var(--tlp-ok); color: #fff; }
.btn-reject { background: var(--tlp-danger); color: #fff; }
.btn-secondary {
  background: #fff;
  color: var(--tlp-slate);
  border-color: var(--tlp-border);
}
.btn-ghost {
  background: transparent;
  color: #fff;
  border-color: rgba(255, 255, 255, 0.35);
  min-height: 36px;
  padding: 0.35rem 0.7rem;
  font-size: 0.85rem;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
  margin-top: 0.75rem;
}
label {
  display: block;
  font-size: 0.86rem;
  font-weight: 600;
  margin-bottom: 0.25rem;
}
input[type="text"], input[type="email"], input[type="search"], select, textarea {
  width: 100%;
  min-height: 44px;
  padding: 0.55rem 0.7rem;
  border: 1px solid var(--tlp-border);
  border-radius: 8px;
  font: inherit;
  background: #fff;
  color: var(--tlp-slate);
  margin-bottom: 0.75rem;
}
textarea { min-height: 88px; }
.table-wrap { overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.92rem;
}
th, td {
  text-align: left;
  padding: 0.55rem 0.65rem;
  border-bottom: 1px solid var(--tlp-border);
}
th { color: var(--tlp-muted); font-weight: 600; background: #faf8f5; }
.meta { font-size: 0.84rem; color: var(--tlp-muted); }
.alert {
  padding: 0.75rem 1rem;
  border-radius: 8px;
  margin-bottom: 1rem;
  background: #fde2e2;
  color: var(--tlp-danger);
  border: 1px solid #f5bcbc;
}
.alert-info {
  background: #eef4fb;
  color: #1d4b7a;
  border-color: #c8dcf2;
}
pre.payload-box {
  background: #faf8f5;
  border: 1px solid var(--tlp-border);
  border-radius: 6px;
  padding: 0.65rem;
  font-size: 0.82rem;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
.login-shell {
  max-width: 440px;
  margin: 3rem auto;
  padding: 0 1rem;
}
"""


def _h(value: Any) -> str:
    return escape(str(value), quote=True)


def _field(record: Any, key: str, default: Any = "") -> Any:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _state_badge(state: str) -> str:
    cls = {
        "pending_office_review": "badge badge-pending",
        "conflict_flagged": "badge badge-conflict",
        "approved": "badge badge-approved",
        "rejected": "badge badge-rejected",
    }.get(state, "badge")
    return f'<span class="{cls}">{_h(state)}</span>'


def _render_layout(
    *,
    title: str,
    body_html: str,
    session: SessionUser | None,
    active_nav: str = "",
) -> HTMLResponse:
    nav_items = [
        ("dashboard", "/app/", "Dashboard"),
        ("drafts", "/app/drafts", "Drafts"),
        ("jobs", "/app/jobs", "Jobs"),
        ("documents", "/app/documents", "Documents"),
        ("briefs", "/app/briefs", "Briefs"),
        ("dossier", "/app/dossier", "Dossier"),
    ]
    if session is not None:
        nav_links = "".join(
            f'<a href="{href}" class="{"active" if key == active_nav else ""}">{_h(label)}</a>'
            for key, href, label in nav_items
            if key != "dossier" or session.role in OFFICE_DECISION_ROLES
        )
        topbar = (
            '<header class="topbar"><div class="topbar-inner">'
            f'<a class="brand" href="/app/">{_h(TLP_COMPANY_NAME)} Office</a>'
            f'<nav class="nav" aria-label="Primary">{nav_links}</nav>'
            '<div class="user-bar">'
            f'<span>{_h(session.name)} ({_h(session.role)})</span>'
            '<form method="post" action="/app/logout" style="margin:0">'
            f'<input type="hidden" name="csrf_token" value="{_h(session.csrf_token)}"/>'
            '<button type="submit" class="btn btn-ghost">Sign out</button>'
            "</form>"
            "</div></div></header>"
        )
        content = f'<main class="container">{body_html}</main>'
    else:
        topbar = (
            '<header class="topbar"><div class="topbar-inner">'
            f'<span class="brand">{_h(TLP_COMPANY_NAME)} Office</span>'
            "</div></header>"
        )
        content = f'<main class="login-shell">{body_html}</main>'

    html = (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8"/>'
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>'
        f"<title>{_h(title)} — {_h(TLP_COMPANY_NAME)}</title>"
        f"<style>{_APP_CSS}</style>"
        "</head>"
        f"<body>{topbar}{content}</body>"
        "</html>"
    )
    return HTMLResponse(content=html)


def _draft_summary_text(payload: dict[str, Any]) -> str:
    summary_parts: list[str] = []
    for key in (
        "owner_name",
        "customer_name",
        "worker_name",
        "service_address",
        "job_reference",
        "job_number",
        "summary",
        "scope_of_work",
        "work_to_be_performed",
        "project_summary",
        "subject",
        "vendor",
    ):
        val = payload.get(key)
        if val:
            summary_parts.append(f"{key}: {val}")
    if summary_parts:
        return " | ".join(summary_parts[:5])
    sanitized = {k: v for k, v in payload.items() if k != "html"}
    return json.dumps(sanitized, sort_keys=True, default=str)[:400]


def _callback_redirect_uri(request: Request, public_base_url: str) -> str:
    base = public_base_url.strip().rstrip("/")
    if base:
        return f"{base}/app/auth/google/callback"
    return str(request.url_for("web_ui_google_callback"))


def build_web_ui_router(
    store: Store | SurrealStore,
    tool_ctx: TLPToolContext,
    *,
    session_secret: str,
    google_client_id: str = "",
    google_client_secret: str = "",
    public_base_url: str = "",
    allowed_domain: str = "threelittlepigsmasonry.ca",
    allowed_emails: frozenset[str] = frozenset(),
    allow_dev_login: bool = False,
    google_exchange_fn: GoogleExchangeFn | None = None,
) -> APIRouter:
    """Build the FastAPI APIRouter for the TLP Office Web App mounted at ``/app``."""
    router = APIRouter(prefix="/app", tags=["tlp-web-ui"])

    def _current_session(request: Request) -> SessionUser | None:
        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        return verify_session_token(raw_cookie, secret=session_secret)

    def _require_get_session(request: Request) -> SessionUser | RedirectResponse:
        session = _current_session(request)
        if session is None:
            return RedirectResponse(url="/app/login", status_code=303)
        return session

    def _require_post_session(request: Request) -> SessionUser:
        session = _current_session(request)
        if session is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        return session

    # ── Authentication Routes ───────────────────────────────────────────────────────────────

    @router.get("/login", response_class=HTMLResponse)
    async def login_page(request: Request, error: str = "") -> Response:
        if _current_session(request) is not None:
            return RedirectResponse(url="/app/", status_code=303)
        error_html = f'<div class="alert">{_h(error)}</div>' if error.strip() else ""
        sso_configured = bool(google_client_id.strip() and session_secret.strip())
        sso_button = (
            '<a class="btn btn-primary" style="width:100%" href="/app/auth/google/start">'
            "Sign in with Google Workspace"
            "</a>"
            if sso_configured
            else '<div class="alert alert-info">Google Workspace SSO is not configured yet.</div>'
        )
        dev_block = ""
        if allow_dev_login:
            dev_block = (
                '<hr style="border:none;border-top:1px solid var(--tlp-border);margin:1.25rem 0"/>'
                "<h3>Local Dev Preview</h3>"
                '<form method="post" action="/app/auth/dev-login">'
                '<label for="dev-role">Role</label>'
                '<select id="dev-role" name="role">'
                '<option value="office">Office (Barbara)</option>'
                '<option value="owner">Owner (David)</option>'
                '<option value="foreman">Foreman</option>'
                '<option value="admin">Admin</option>'
                "</select>"
                '<button type="submit" class="btn btn-secondary" style="width:100%">'
                "Enter Dev Preview"
                "</button>"
                "</form>"
            )
        body = (
            '<div class="card">'
            f"<h1>{_h(TLP_COMPANY_NAME)}</h1>"
            f'<p class="subtitle">Office operations portal for {_h(allowed_domain)} staff.</p>'
            f"{error_html}{sso_button}{dev_block}"
            "</div>"
        )
        return _render_layout(title="Sign In", body_html=body, session=None)

    @router.get("/auth/google/start")
    async def google_auth_start(request: Request) -> Response:
        if not google_client_id.strip() or not session_secret.strip():
            raise HTTPException(status_code=503, detail="Google Workspace SSO is not configured")
        state = sign_oauth_state("google_sso", session_secret)
        redirect_uri = _callback_redirect_uri(request, public_base_url)
        auth_url = build_google_auth_url(
            google_client_id,
            redirect_uri,
            state,
            hosted_domain=allowed_domain,
        )
        return RedirectResponse(url=auth_url, status_code=302)

    @router.get("/auth/google/callback", name="web_ui_google_callback")
    async def google_auth_callback(
        request: Request,
        code: str | None = None,
        state: str | None = None,
    ) -> Response:
        if not code:
            raise HTTPException(status_code=400, detail="Missing authorization code")
        if not verify_oauth_state(state, "google_sso", session_secret):
            store.append_audit(
                actor="web_ui_sso",
                action="web_ui.google_sso.invalid_state",
                target_id=None,
                details={},
            )
            raise HTTPException(status_code=400, detail="Invalid or expired SSO state")

        redirect_uri = _callback_redirect_uri(request, public_base_url)
        try:
            if google_exchange_fn is not None:
                profile = await google_exchange_fn(code, redirect_uri)
            else:
                if not google_client_id.strip() or not google_client_secret.strip():
                    raise HTTPException(status_code=503, detail="Google SSO credentials not configured")
                profile = await exchange_google_code(
                    code,
                    client_id=google_client_id,
                    client_secret=google_client_secret,
                    redirect_uri=redirect_uri,
                )
        except HTTPException:
            raise
        except Exception as exc:
            store.append_audit(
                actor="web_ui_sso",
                action="web_ui.google_sso.exchange_failed",
                target_id=None,
                details={"error": type(exc).__name__},
            )
            raise HTTPException(status_code=502, detail="Failed to verify Google Workspace login") from exc

        email = str(profile.get("email", "")).strip().lower()
        name = str(profile.get("name", "")).strip()
        email_verified = bool(profile.get("email_verified", False))
        role = resolve_workspace_role(
            email,
            allowed_domain=allowed_domain,
            allowed_emails=allowed_emails,
            email_verified=email_verified,
            store=store,
        )
        if role is None:
            store.append_audit(
                actor=email or "unknown",
                action="web_ui.google_sso.unauthorized_email",
                target_id=None,
                details={"email_verified": email_verified},
            )
            raise HTTPException(status_code=403, detail="Google account is not authorized for TLP Office")

        _, token = create_session_token(
            email=email,
            name=name or email,
            role=role,
            secret=session_secret,
        )
        store.append_audit(
            actor=email,
            action="web_ui.google_sso.login",
            target_id=None,
            details={"role": role},
        )
        resp = RedirectResponse(url="/app/", status_code=303)
        set_session_cookie(resp, token, secure=is_https_request(request, public_base_url))
        return resp

    @router.post("/auth/dev-login")
    async def dev_preview_login(request: Request) -> Response:
        if not allow_dev_login:
            raise HTTPException(status_code=404, detail="Not found")
        form = await request.form()
        raw_role = str(form.get("role", "office")).strip().lower()
        if raw_role not in WEB_UI_ROLES:
            raise HTTPException(status_code=400, detail="Invalid role")
        email = f"{raw_role}@{allowed_domain or 'threelittlepigsmasonry.ca'}"
        _, token = create_dev_preview_session(
            allow_dev_login=True,
            secret=session_secret,
            email=email,
            name=f"TLP {raw_role.title()} (Dev)",
            role=cast(Role, raw_role),
        )
        resp = RedirectResponse(url="/app/", status_code=303)
        set_session_cookie(resp, token, secure=is_https_request(request, public_base_url))
        return resp

    @router.post("/logout")
    async def logout(request: Request) -> Response:
        session = _current_session(request)
        if session is not None:
            form = await request.form()
            if not verify_csrf_token(session, str(form.get("csrf_token", ""))):
                raise HTTPException(status_code=403, detail="Invalid CSRF token")
        resp = RedirectResponse(url="/app/login", status_code=303)
        clear_session_cookie(resp, secure=is_https_request(request, public_base_url))
        return resp

    # ── Dashboard ───────────────────────────────────────────────────────────────────────────

    @router.get("", response_class=HTMLResponse)
    @router.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request) -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        pending = store.list_drafts(state="pending_office_review", limit=500)
        conflicts = store.list_drafts(state="conflict_flagged", limit=500)
        all_drafts = store.list_drafts(limit=500)
        doc_count = sum(1 for d in all_drafts if str(_field(d, "draft_type")) in DOCUMENT_DRAFT_TYPES)
        jobs = store.list_jobs(limit=200) if hasattr(store, "list_jobs") else []

        dossier_link = (
            '<a class="btn btn-secondary" href="/app/dossier">Address Dossier</a>'
            if session.role in OFFICE_DECISION_ROLES
            else ""
        )
        body = (
            f"<h1>Welcome, {_h(session.name)}</h1>"
            '<p class="subtitle">Draft-first operational command center. Nothing posts externally without approval.</p>'
            '<div class="grid">'
            f'<div class="card"><div class="kpi-value">{len(pending)}</div><div class="kpi-label">Pending Office Review</div></div>'
            f'<div class="card"><div class="kpi-value">{len(conflicts)}</div><div class="kpi-label">Conflict Flagged</div></div>'
            f'<div class="card"><div class="kpi-value">{doc_count}</div><div class="kpi-label">Document Drafts</div></div>'
            f'<div class="card"><div class="kpi-value">{len(jobs)}</div><div class="kpi-label">Tracked Jobs</div></div>'
            "</div>"
            '<div class="card">'
            "<h2>Quick Actions</h2>"
            '<div class="actions">'
            '<a class="btn btn-primary" href="/app/drafts">Review Draft Queue</a>'
            '<a class="btn btn-secondary" href="/app/jobs">Job Cards &amp; Budgets</a>'
            '<a class="btn btn-secondary" href="/app/documents">Branded Documents</a>'
            '<a class="btn btn-secondary" href="/app/briefs">Daily Brief</a>'
            f"{dossier_link}"
            "</div></div>"
        )
        return _render_layout(title="Dashboard", body_html=body, session=session, active_nav="dashboard")

    # ── Draft Approval Queue ────────────────────────────────────────────────────────────────

    @router.get("/drafts", response_class=HTMLResponse)
    async def drafts_queue(request: Request) -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        conflicts = list(store.list_drafts(state="conflict_flagged", limit=200))
        pending = list(store.list_drafts(state="pending_office_review", limit=200))
        queue = conflicts + pending
        can_decide = session.role in OFFICE_DECISION_ROLES

        cards: list[str] = []
        for draft in queue:
            draft_id = str(_field(draft, "draft_id"))
            draft_type = str(_field(draft, "draft_type"))
            state = str(_field(draft, "state"))
            content_hash = str(_field(draft, "content_hash"))
            created_at = str(_field(draft, "created_at"))
            created_by = str(_field(draft, "created_by_phone"))
            payload = _field(draft, "payload", {})
            payload_dict = payload if isinstance(payload, dict) else {}
            summary = _draft_summary_text(payload_dict)

            print_link = (
                f'<a class="btn btn-secondary" href="/app/documents/{_h(draft_id)}/print">Preview / Print</a>'
                if draft_type in DOCUMENT_DRAFT_TYPES
                and (can_decide or draft_type == "work_order")
                else ""
            )
            if can_decide:
                decision_html = (
                    f'<form method="post" action="/app/drafts/{_h(draft_id)}/decision" style="margin-top:0.75rem">'
                    f'<input type="hidden" name="csrf_token" value="{_h(session.csrf_token)}"/>'
                    f'<input type="hidden" name="draft_content_hash" value="{_h(content_hash)}"/>'
                    '<label>Review note (optional)</label>'
                    '<input type="text" name="reason" placeholder="Reason or approval note" maxlength="500"/>'
                    '<div class="actions">'
                    '<button type="submit" name="decision" value="approved" class="btn btn-approve">Approve</button>'
                    '<button type="submit" name="decision" value="rejected" class="btn btn-reject">Reject</button>'
                    f"{print_link}"
                    "</div></form>"
                )
            else:
                decision_html = (
                    '<p class="meta">Read-only view: office or owner role required to approve or reject.</p>'
                    + (f'<div class="actions">{print_link}</div>' if print_link else "")
                )

            cards.append(
                '<div class="card">'
                f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem">'
                f'<strong>{_h(draft_type)}</strong> {_state_badge(state)}</div>'
                f'<div class="meta">ID: {_h(draft_id)} | Hash: <code>{_h(content_hash[:12])}</code> | '
                f'Created: {_h(created_at)} | By: {_h(created_by or "web")}</div>'
                f'<pre class="payload-box">{_h(summary)}</pre>'
                f"{decision_html}"
                "</div>"
            )

        content_html = (
            "".join(cards)
            if cards
            else '<div class="card"><p class="meta">No drafts currently waiting for office review.</p></div>'
        )
        body = (
            "<h1>Draft Approval Queue</h1>"
            f'<p class="subtitle">{len(conflicts)} conflict-flagged, {len(pending)} pending review.</p>'
            f"{content_html}"
        )
        return _render_layout(title="Draft Queue", body_html=body, session=session, active_nav="drafts")

    @router.post("/drafts/{draft_id}/decision")
    async def decide_draft(draft_id: str, request: Request) -> Response:
        session = _require_post_session(request)
        if session.role not in OFFICE_DECISION_ROLES:
            raise HTTPException(status_code=403, detail="Office or owner role required")

        form = await request.form()
        if not verify_csrf_token(session, str(form.get("csrf_token", ""))):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

        decision = str(form.get("decision") or form.get("new_state") or "").strip().lower()
        if decision not in {"approved", "rejected"}:
            raise HTTPException(status_code=400, detail="Decision must be 'approved' or 'rejected'")
        content_hash = str(
            form.get("draft_content_hash") or form.get("expected_content_hash") or ""
        ).strip()
        if not content_hash:
            raise HTTPException(status_code=400, detail="Missing draft_content_hash")
        reason = str(form.get("reason", "")).strip()[:500]

        if not hasattr(store, "transition_draft"):
            raise HTTPException(status_code=503, detail="SurrealStore required for draft transitions")

        store_actor_role = "admin" if session.role in {"owner", "admin"} else "office"
        try:
            store.transition_draft(  # type: ignore[union-attr]
                draft_id,
                expected_content_hash=content_hash,
                new_state=cast(Literal["approved", "rejected"], decision),
                actor=session.email,
                actor_role=store_actor_role,
                reason=reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return RedirectResponse(url="/app/drafts", status_code=303)

    # ── Jobs & 6-Category Budget / Variance View ────────────────────────────────────────────

    @router.get("/jobs", response_class=HTMLResponse)
    async def jobs_view(request: Request) -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        jobs = store.list_jobs(limit=200) if hasattr(store, "list_jobs") else []
        drafts = store.list_drafts(limit=500)
        can_see_financials = session.role in OFFICE_DECISION_ROLES

        draft_spend_by_job: dict[str, dict[str, float]] = {}
        draft_count_by_job: dict[str, int] = {}
        for d in drafts:
            payload = _field(d, "payload", {})
            if not isinstance(payload, dict):
                continue
            ref = str(payload.get("job_reference") or payload.get("job_number") or "").strip().upper()
            if not ref:
                continue
            draft_count_by_job[ref] = draft_count_by_job.get(ref, 0) + 1
            if str(_field(d, "draft_type")) in {"receipt_expense", "bill", "purchase"}:
                cat = str(payload.get("category", "other_job_expenses")).strip().lower()
                amt = float(payload.get("total_amount") or payload.get("amount") or 0.0)
                bucket = draft_spend_by_job.setdefault(ref, {})
                bucket[cat] = round(bucket.get(cat, 0.0) + amt, 2)

        job_cards: list[str] = []
        for job in jobs:
            job_num = str(job.job_number)
            linked_drafts = draft_count_by_job.get(job_num.upper(), 0)
            if can_see_financials:
                budget_dict = job.budgets.model_dump()
                spent_dict = draft_spend_by_job.get(job_num.upper(), {})
                rows_html = []
                total_budget = 0.0
                total_draft_spend = 0.0
                for key, label in JOB_BUDGET_CATEGORIES:
                    budgeted = float(budget_dict.get(key, 0.0))
                    staged = float(spent_dict.get(key, 0.0))
                    variance = round(budgeted - staged, 2)
                    total_budget += budgeted
                    total_draft_spend += staged
                    var_badge = (
                        '<span class="badge badge-conflict">Overrun</span>'
                        if budgeted > 0 and staged > budgeted
                        else '<span class="badge badge-approved">On Track</span>'
                    )
                    rows_html.append(
                        f"<tr><td>{_h(label)}</td><td>${budgeted:,.2f}</td>"
                        f"<td>${staged:,.2f}</td><td>${variance:,.2f}</td><td>{var_badge}</td></tr>"
                    )
                table_html = (
                    '<div class="table-wrap"><table>'
                    "<thead><tr><th>Category</th><th>Budget</th><th>Staged Draft Spend</th><th>Remaining</th><th>Status</th></tr></thead>"
                    f"<tbody>{''.join(rows_html)}</tbody>"
                    f"<tfoot><tr><th>Total</th><th>${total_budget:,.2f}</th>"
                    f"<th>${total_draft_spend:,.2f}</th><th>${total_budget - total_draft_spend:,.2f}</th><th></th></tr></tfoot>"
                    "</table></div>"
                )
                header_meta = (
                    f"Work: {_h(job.work_type)} | Status: {_h(job.status)} | "
                    f"Contract (Net): ${job.contract_amount_net:,.2f} | Linked Drafts: {linked_drafts}"
                )
            else:
                header_meta = (
                    f"Work: {_h(job.work_type)} | Status: {_h(job.status)} | "
                    f"Window: {_h(job.scheduled_window or 'TBD')} | Linked Drafts: {linked_drafts}"
                )
                table_html = (
                    f'<p class="meta">Next step: {_h(job.next_step or "Awaiting dispatch update")} '
                    "(Cost-free field view)</p>"
                )

            job_cards.append(
                '<div class="card">'
                f"<h2>Job {_h(job_num)}</h2>"
                f'<p class="meta">{header_meta}</p>'
                f"{table_html}"
                "</div>"
            )

        content_html = (
            "".join(job_cards)
            if job_cards
            else '<div class="card"><p class="meta">No jobs recorded in the operational store yet.</p></div>'
        )
        body = (
            "<h1>Job Cards &amp; 6-Category Variance</h1>"
            '<p class="subtitle">Operational budgets and staged draft spend across all 6 TLP job cost categories.</p>'
            f"{content_html}"
        )
        return _render_layout(title="Jobs", body_html=body, session=session, active_nav="jobs")

    # ── Branded Documents & Print / PDF Export ──────────────────────────────────────────────

    @router.get("/documents", response_class=HTMLResponse)
    async def documents_view(request: Request) -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        can_see_priced = session.role in OFFICE_DECISION_ROLES
        drafts = store.list_drafts(limit=500)
        doc_rows: list[str] = []
        for d in drafts:
            dtype = str(_field(d, "draft_type"))
            if dtype not in DOCUMENT_DRAFT_TYPES:
                continue
            if not can_see_priced and dtype != "work_order":
                continue
            draft_id = str(_field(d, "draft_id"))
            state = str(_field(d, "state"))
            payload = _field(d, "payload", {})
            payload_dict = payload if isinstance(payload, dict) else {}
            owner = str(payload_dict.get("owner_name") or payload_dict.get("recipient_name") or "")
            addr = str(payload_dict.get("service_address") or "")
            doc_rows.append(
                "<tr>"
                f"<td><code>{_h(draft_id)}</code></td>"
                f"<td>{_h(dtype)}</td>"
                f"<td>{_state_badge(state)}</td>"
                f"<td>{_h(owner)}</td>"
                f"<td>{_h(addr)}</td>"
                f'<td><a class="btn btn-secondary" href="/app/documents/{_h(draft_id)}/print">Print / PDF</a></td>'
                "</tr>"
            )

        table_html = (
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Draft ID</th><th>Type</th><th>State</th><th>Customer</th><th>Address</th><th>Action</th></tr></thead>"
            f"<tbody>{''.join(doc_rows)}</tbody></table></div>"
            if doc_rows
            else '<p class="meta">No generated document drafts yet.</p>'
        )

        quote_form = ""
        if can_see_priced:
            quote_form = (
                '<div class="card">'
                "<h2>Stage New Quote Draft</h2>"
                '<form method="post" action="/app/documents/stage">'
                f'<input type="hidden" name="csrf_token" value="{_h(session.csrf_token)}"/>'
                '<input type="hidden" name="doc_kind" value="quote"/>'
                '<label>Customer Name</label><input type="text" name="owner_name" required/>'
                '<label>Service Address</label><input type="text" name="service_address" required/>'
                '<label>Phone</label><input type="text" name="phone" required/>'
                '<label>Email</label><input type="email" name="email" required/>'
                '<label>Scope of Work</label><textarea name="scope_of_work" required></textarea>'
                '<button type="submit" class="btn btn-primary">Stage Quote Draft</button>'
                "</form></div>"
            )

        wo_form = (
            '<div class="card">'
            "<h2>Stage Cost-Free Work Order Draft</h2>"
            '<form method="post" action="/app/documents/stage">'
            f'<input type="hidden" name="csrf_token" value="{_h(session.csrf_token)}"/>'
            '<input type="hidden" name="doc_kind" value="work_order"/>'
            '<label>Job Reference (optional)</label><input type="text" name="job_reference" placeholder="TLP-2026-01"/>'
            '<label>Customer Name</label><input type="text" name="owner_name" required/>'
            '<label>Service Address</label><input type="text" name="service_address" required/>'
            '<label>Primary Contact Phone</label><input type="text" name="phone" required/>'
            '<label>Email</label><input type="email" name="email" required/>'
            '<label>Work To Be Performed</label><textarea name="work_to_be_performed" required></textarea>'
            '<button type="submit" class="btn btn-primary">Stage Work Order Draft</button>'
            "</form></div>"
        )

        body = (
            "<h1>Branded TLP Documents</h1>"
            '<p class="subtitle">Generated Quote, Contract, Work Order, Invoice, Receipt, and Letterhead drafts.</p>'
            f'<div class="card"><h2>Generated Document Drafts</h2>{table_html}</div>'
            f'<div class="grid">{quote_form}{wo_form}</div>'
        )
        return _render_layout(title="Documents", body_html=body, session=session, active_nav="documents")

    @router.post("/documents/stage")
    async def stage_document(request: Request) -> Response:
        session = _require_post_session(request)
        form = await request.form()
        if not verify_csrf_token(session, str(form.get("csrf_token", ""))):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

        doc_kind = str(form.get("doc_kind", "")).strip().lower()
        principal = Principal(phone_e164="", role=session.role)
        owner_name = str(form.get("owner_name", "")).strip()
        service_address = str(form.get("service_address", "")).strip()
        phone = str(form.get("phone", "")).strip()
        email = str(form.get("email", "")).strip()

        if doc_kind == "quote":
            scope = str(form.get("scope_of_work", "")).strip()
            if not (owner_name and service_address and scope):
                raise HTTPException(status_code=400, detail="Missing required quote fields")
            result = generate_quote_document(
                tool_ctx,
                principal=principal,
                owner_name=owner_name,
                service_address=service_address,
                phone=phone,
                email=email,
                scope_of_work=scope,
            )
        elif doc_kind == "work_order":
            work = str(form.get("work_to_be_performed", "")).strip()
            job_ref = str(form.get("job_reference", "")).strip()
            if not (owner_name and service_address and work):
                raise HTTPException(status_code=400, detail="Missing required work order fields")
            result = generate_work_order_document(
                tool_ctx,
                principal=principal,
                owner_name=owner_name,
                service_address=service_address,
                primary_contact_phone=phone,
                email=email,
                work_to_be_performed=work,
                job_reference=job_ref,
            )
        else:
            raise HTTPException(status_code=400, detail="Unsupported doc_kind")

        if not result.get("ok"):
            status_code = 403 if result.get("error") == "forbidden" else 400
            raise HTTPException(status_code=status_code, detail=str(result.get("error", "failed")))

        return RedirectResponse(url=f"/app/documents/{result['draft_id']}/print", status_code=303)

    @router.get("/documents/{draft_id}/print")
    async def print_document(draft_id: str, request: Request, format: str = "html") -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        draft = store.get_draft(draft_id)
        if draft is None:
            raise HTTPException(status_code=404, detail="Document draft not found")
        dtype = str(_field(draft, "draft_type"))
        if dtype not in DOCUMENT_DRAFT_TYPES:
            raise HTTPException(status_code=404, detail="Draft is not a printable document")
        if session.role == "foreman" and dtype != "work_order":
            raise HTTPException(status_code=403, detail="Foreman access is restricted to cost-free work orders")

        payload = _field(draft, "payload", {})
        payload_dict = payload if isinstance(payload, dict) else {}
        raw_html = str(payload_dict.get("html", "")).strip()
        if not raw_html:
            raw_html = (
                f"<header><h1>{_h(TLP_COMPANY_NAME)} — {_h(dtype)}</h1></header>"
                f"<section><pre>{_h(_draft_summary_text(payload_dict))}</pre></section>"
            )

        title = f"{TLP_COMPANY_NAME} — {dtype.replace('_', ' ').title()} ({draft_id})"
        if format.strip().lower() == "pdf":
            pdf_bytes = render_pdf_bytes(raw_html)
            if pdf_bytes is not None:
                return Response(
                    content=pdf_bytes,
                    media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{draft_id}.pdf"'},
                )
        return HTMLResponse(content=wrap_print_html(raw_html, title=title))

    # ── Role-Scoped Daily Briefs ────────────────────────────────────────────────────────────

    @router.get("/briefs", response_class=HTMLResponse)
    async def briefs_view(request: Request, view: str = "", date: str = "") -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session

        allowed_views: tuple[Role, ...]
        if session.role in {"owner", "admin"}:
            allowed_views = ("owner", "office", "foreman")
        elif session.role == "office":
            allowed_views = ("office", "foreman")
        else:
            allowed_views = ("foreman",)

        requested = view.strip().lower()
        effective_role: Role = (
            cast(Role, requested) if requested in allowed_views else allowed_views[0]
        )

        brief = generate_daily_brief(
            tool_ctx,
            principal=Principal(phone_e164="", role=effective_role),
            brief_date=date.strip() or None,
        )

        tabs = "".join(
            f'<a class="btn {"btn-primary" if r == effective_role else "btn-secondary"}" '
            f'href="/app/briefs?view={_h(r)}">{_h({"owner": "David (Owner)", "office": "Barbara (Office)", "foreman": "Foreman"}[r])}</a>'
            for r in allowed_views
        )

        if brief.get("role") == "foreman":
            assignments = brief.get("crew_assignments", [])
            missing = brief.get("missing_hours", [])
            rows = "".join(
                f"<tr><td>{_h(a.get('worker_name'))}</td><td>{_h(a.get('job_reference'))}</td>"
                f"<td>{_h(a.get('start_time'))}</td><td>{_h(a.get('materials_note'))}</td></tr>"
                for a in assignments
            )
            detail_html = (
                "<h2>Foreman Crew Schedule (Cost-Free)</h2>"
                + (
                    '<div class="table-wrap"><table><thead><tr><th>Worker</th><th>Job</th><th>Start</th><th>Materials</th></tr></thead>'
                    f"<tbody>{rows}</tbody></table></div>"
                    if rows
                    else '<p class="meta">No crew assignments scheduled for this date.</p>'
                )
                + f'<p class="meta" style="margin-top:0.75rem">Missing hours: {_h(", ".join(missing) if missing else "None")}</p>'
            )
        elif brief.get("role") == "barbara":
            detail_html = (
                "<h2>Barbara Office Daily Brief</h2>"
                f"<p><strong>Pending Drafts:</strong> {int(brief.get('pending_draft_count', 0))}</p>"
                f"<p><strong>Conflict Flagged:</strong> {int(brief.get('conflict_flagged_count', 0))}</p>"
                f"<p><strong>Overdue Invoices:</strong> {len(brief.get('overdue_invoices', []))}</p>"
                f'<p class="meta">Financials source: {_h(brief.get("financials_source", ""))}</p>'
            )
        else:
            detail_html = (
                "<h2>David Executive Daily Brief</h2>"
                f"<p><strong>Variance Alerts:</strong> {len(brief.get('variance_alerts', []))}</p>"
                f"<p><strong>Overdue AR Total:</strong> ${float(brief.get('overdue_ar_total', 0.0)):,.2f}</p>"
                f"<p><strong>Overdue Invoice Count:</strong> {int(brief.get('overdue_invoice_count', 0))}</p>"
                f'<p class="meta">Financials source: {_h(brief.get("financials_source", ""))}</p>'
            )

        body = (
            "<h1>Role-Scoped Daily Briefs</h1>"
            f'<p class="subtitle">Brief date: {_h(brief.get("date", ""))}</p>'
            f'<div class="actions" style="margin-bottom:1rem">{tabs}</div>'
            f'<div class="card">{detail_html}</div>'
        )
        return _render_layout(title="Daily Briefs", body_html=body, session=session, active_nav="briefs")

    # ── Per-Address Dossier Search ──────────────────────────────────────────────────────────

    @router.get("/dossier", response_class=HTMLResponse)
    async def dossier_view(request: Request, address: str = "") -> Response:
        session = _require_get_session(request)
        if isinstance(session, RedirectResponse):
            return session
        if session.role not in OFFICE_DECISION_ROLES:
            raise HTTPException(status_code=403, detail="Office or owner role required for address dossier")

        query = address.strip()
        results_html = ""
        if query:
            res = address_get_dossier(
                tool_ctx,
                principal=Principal(phone_e164="", role=session.role),
                service_address=query,
            )
            if not res.get("ok"):
                results_html = f'<div class="alert">Lookup failed: {_h(res.get("error", "unknown"))}</div>'
            else:
                records = res.get("records", [])
                if records:
                    rows = "".join(
                        "<tr>"
                        f"<td><code>{_h(r.get('draft_id'))}</code></td>"
                        f"<td>{_h(r.get('draft_type'))}</td>"
                        f"<td>{_state_badge(str(r.get('state', '')))}</td>"
                        f"<td>{_h(r.get('created_at'))}</td>"
                        f"<td>{_h(r.get('summary'))}</td>"
                        "</tr>"
                        for r in records
                    )
                    results_html = (
                        '<div class="card">'
                        f"<h2>Dossier for {_h(res.get('service_address'))} ({int(res.get('record_count', 0))} records)</h2>"
                        '<div class="table-wrap"><table>'
                        "<thead><tr><th>Draft ID</th><th>Type</th><th>State</th><th>Created</th><th>Summary</th></tr></thead>"
                        f"<tbody>{rows}</tbody></table></div></div>"
                    )
                else:
                    results_html = (
                        '<div class="card">'
                        f'<p class="meta">No records found for "{_h(query)}".</p>'
                        "</div>"
                    )

        body = (
            "<h1>Per-Address Property Dossier</h1>"
            '<p class="subtitle">Search any street address across quotes, photos, contracts, work orders, invoices, receipts, and deficiencies.</p>'
            '<div class="card">'
            '<form method="get" action="/app/dossier">'
            '<label for="address">Street Address</label>'
            f'<input id="address" type="search" name="address" value="{_h(query)}" placeholder="e.g. 42 Oakview Ave, Toronto"/>'
            '<button type="submit" class="btn btn-primary">Search Dossier</button>'
            "</form></div>"
            f"{results_html}"
        )
        return _render_layout(title="Address Dossier", body_html=body, session=session, active_nav="dossier")

    return router


__all__ = ["DOCUMENT_DRAFT_TYPES", "JOB_BUDGET_CATEGORIES", "build_web_ui_router"]
