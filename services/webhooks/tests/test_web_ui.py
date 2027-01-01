from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from tlp_core.access import Principal
from tlp_core.documents import generate_quote_document, generate_work_order_document
from tlp_core.models import JobCardBudget, JobRecordModel
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_webhooks.auth import (
    SESSION_COOKIE_NAME,
    build_google_auth_url,
    create_dev_preview_session,
    create_session_token,
    resolve_workspace_role,
    verify_csrf_token,
    verify_session_token,
)
from tlp_webhooks.pdf_export import render_pdf_bytes, wrap_print_html
from tlp_webhooks.web_ui import build_web_ui_router

SESSION_SECRET = "test-session-secret-32-bytes-minimum"


def _make_test_app(
    *,
    store: SurrealStore | None = None,
    allow_dev_login: bool = False,
    public_base_url: str = "",
    allowed_emails: frozenset[str] = frozenset(),
    google_exchange_fn: Any = None,
) -> tuple[FastAPI, SurrealStore, TLPToolContext]:
    active_store = store or SurrealStore("mem://")
    tool_ctx = TLPToolContext(store=active_store, office_transfer_target="tel:+14165550100")
    app = FastAPI()
    router = build_web_ui_router(
        active_store,
        tool_ctx,
        session_secret=SESSION_SECRET,
        google_client_id="google-client-123",
        google_client_secret="google-secret-456",
        public_base_url=public_base_url,
        allowed_domain="threelittlepigsmasonry.ca",
        allowed_emails=allowed_emails,
        allow_dev_login=allow_dev_login,
        google_exchange_fn=google_exchange_fn,
    )
    app.include_router(router)
    return app, active_store, tool_ctx


def _login_client(
    app: FastAPI,
    *,
    email: str = "barbara@threelittlepigsmasonry.ca",
    name: str = "Barbara",
    role: str = "office",
) -> tuple[TestClient, str]:
    user, token = create_session_token(
        email=email,
        name=name,
        role=role,  # type: ignore[arg-type]
        secret=SESSION_SECRET,
    )
    client = TestClient(app)
    client.cookies.set(SESSION_COOKIE_NAME, token, path="/app")
    return client, user.csrf_token


def test_auth_helpers_cookie_csrf_and_dev_guard() -> None:
    user, token = create_session_token(
        email="David@ThreeLittlePigsMasonry.ca",
        name="David",
        role="owner",
        secret=SESSION_SECRET,
        ttl_seconds=300,
        now=1000,
    )
    assert user.email == "david@threelittlepigsmasonry.ca"
    verified = verify_session_token(token, secret=SESSION_SECRET, now=1200)
    assert verified == user
    assert verify_session_token(token, secret=SESSION_SECRET, now=1301) is None
    assert verify_session_token(token + "x", secret=SESSION_SECRET, now=1200) is None
    assert verify_session_token(token, secret="wrong-secret", now=1200) is None

    assert verify_csrf_token(user, user.csrf_token) is True
    assert verify_csrf_token(user, "wrong-csrf") is False
    assert verify_csrf_token(user, "") is False

    with pytest.raises(PermissionError):
        create_dev_preview_session(allow_dev_login=False, secret=SESSION_SECRET)

    dev_user, dev_token = create_dev_preview_session(allow_dev_login=True, secret=SESSION_SECRET)
    assert verify_session_token(dev_token, secret=SESSION_SECRET) == dev_user

    url = build_google_auth_url("cid", "https://example.com/cb", "st123", hosted_domain="threelittlepigsmasonry.ca")
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    assert parsed.netloc == "accounts.google.com"
    assert qs["client_id"] == ["cid"]
    assert qs["state"] == ["st123"]
    assert qs["hd"] == ["threelittlepigsmasonry.ca"]

    assert resolve_workspace_role("david@threelittlepigsmasonry.ca") == "owner"
    assert resolve_workspace_role("barbara@threelittlepigsmasonry.ca") == "office"
    assert resolve_workspace_role("foreman@threelittlepigsmasonry.ca") == "foreman"
    assert resolve_workspace_role("outsider@gmail.com") is None
    assert resolve_workspace_role("david@threelittlepigsmasonry.ca", email_verified=False) is None
    assert resolve_workspace_role(
        "christine@partner.ca",
        allowed_emails=frozenset({"christine@partner.ca"}),
    ) == "office"


def test_unauthenticated_redirects_and_dev_login_disabled_by_default() -> None:
    app, _, _ = _make_test_app(allow_dev_login=False)
    client = TestClient(app)

    for path in ("/app/", "/app/drafts", "/app/jobs", "/app/documents", "/app/briefs", "/app/dossier"):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/app/login"

    login_resp = client.get("/app/login")
    assert login_resp.status_code == 200
    assert "Sign in with Google Workspace" in login_resp.text
    assert "Local Dev Preview" not in login_resp.text

    assert client.post("/app/auth/dev-login", data={"role": "office"}).status_code == 404
    assert client.post("/app/drafts/drf_1/decision", data={"decision": "approved"}).status_code == 401


def test_google_sso_start_callback_and_logout() -> None:
    async def _fake_exchange(code: str, redirect_uri: str) -> dict[str, Any]:
        assert redirect_uri == "https://tlp.example.com/app/auth/google/callback"
        if code == "good-code":
            return {
                "email": "barbara@threelittlepigsmasonry.ca",
                "name": "Barbara Office",
                "email_verified": True,
            }
        return {
            "email": "intruder@evil.example",
            "name": "Intruder",
            "email_verified": True,
        }

    app, _, _ = _make_test_app(
        public_base_url="https://tlp.example.com",
        google_exchange_fn=_fake_exchange,
    )
    client = TestClient(app, base_url="https://testserver")

    start_resp = client.get("/app/auth/google/start", follow_redirects=False)
    assert start_resp.status_code == 302
    auth_qs = parse_qs(urlparse(start_resp.headers["location"]).query)
    state = auth_qs["state"][0]

    # Invalid state rejected
    bad_state = client.get("/app/auth/google/callback?code=good-code&state=tampered")
    assert bad_state.status_code == 400

    # Unauthorized email rejected
    unauth = client.get(f"/app/auth/google/callback?code=bad-code&state={state}")
    assert unauth.status_code == 403

    # Valid Workspace user gets HttpOnly Secure SameSite=Lax cookie
    ok = client.get(f"/app/auth/google/callback?code=good-code&state={state}", follow_redirects=False)
    assert ok.status_code == 303
    assert ok.headers["location"] == "/app/"
    set_cookie = ok.headers.get("set-cookie", "").lower()
    assert SESSION_COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "secure" in set_cookie

    # Logout enforces CSRF
    dash = client.get("/app/")
    assert dash.status_code == 200
    assert "Barbara Office" in dash.text
    assert client.post("/app/logout", data={"csrf_token": "wrong"}).status_code == 403

    # Extract session CSRF and log out cleanly
    raw_cookie = client.cookies.get(SESSION_COOKIE_NAME)
    session = verify_session_token(raw_cookie, secret=SESSION_SECRET)
    assert session is not None
    logout_resp = client.post("/app/logout", data={"csrf_token": session.csrf_token}, follow_redirects=False)
    assert logout_resp.status_code == 303
    assert logout_resp.headers["location"] == "/app/login"


def test_draft_queue_csrf_and_anti_toctou_approve_reject_flow() -> None:
    app, store, _ = _make_test_app()
    draft1 = store.create_draft(
        draft_type="crew_update",
        payload={"job_reference": "TLP-101", "summary": "Finished chimney crown"},
        created_by_phone="+14165550111",
    )
    draft2 = store.create_draft(
        draft_type="quote_request",
        payload={"caller_name": "Jane Doe", "service_address": "12 Elm St"},
        created_by_phone="+14165550222",
    )

    client, csrf = _login_client(app, email="david@threelittlepigsmasonry.ca", name="David", role="owner")

    # Queue renders both drafts
    q_resp = client.get("/app/drafts")
    assert q_resp.status_code == 200
    assert draft1["draft_id"] in q_resp.text
    assert draft2["draft_id"] in q_resp.text

    # Missing/wrong CSRF -> 403
    csrf_fail = client.post(
        f"/app/drafts/{draft1['draft_id']}/decision",
        data={
            "csrf_token": "bad-csrf",
            "draft_content_hash": draft1["content_hash"],
            "decision": "approved",
        },
    )
    assert csrf_fail.status_code == 403

    # Wrong content hash (TOCTOU protection) -> 409
    toctou_fail = client.post(
        f"/app/drafts/{draft1['draft_id']}/decision",
        data={
            "csrf_token": csrf,
            "draft_content_hash": "stale-hash-000",
            "decision": "approved",
        },
    )
    assert toctou_fail.status_code == 409
    assert store.get_draft(draft1["draft_id"])["state"] == "pending_office_review"  # type: ignore[index]

    # Valid approve -> 303 redirect and state becomes approved
    approve_ok = client.post(
        f"/app/drafts/{draft1['draft_id']}/decision",
        data={
            "csrf_token": csrf,
            "draft_content_hash": draft1["content_hash"],
            "decision": "approved",
            "reason": "Verified with foreman",
        },
        follow_redirects=False,
    )
    assert approve_ok.status_code == 303
    assert approve_ok.headers["location"] == "/app/drafts"
    assert store.get_draft(draft1["draft_id"])["state"] == "approved"  # type: ignore[index]

    # Valid reject -> 303 redirect and state becomes rejected
    reject_ok = client.post(
        f"/app/drafts/{draft2['draft_id']}/decision",
        data={
            "csrf_token": csrf,
            "draft_content_hash": draft2["content_hash"],
            "decision": "rejected",
            "reason": "Duplicate inquiry",
        },
        follow_redirects=False,
    )
    assert reject_ok.status_code == 303
    assert store.get_draft(draft2["draft_id"])["state"] == "rejected"  # type: ignore[index]

    # Foreman cannot approve/reject
    foreman_client, foreman_csrf = _login_client(
        app, email="foreman@threelittlepigsmasonry.ca", name="Mike", role="foreman"
    )
    draft3 = store.create_draft(
        draft_type="crew_update",
        payload={"job_reference": "TLP-102", "summary": "Started parging"},
        created_by_phone="+14165550111",
    )
    foreman_resp = foreman_client.post(
        f"/app/drafts/{draft3['draft_id']}/decision",
        data={
            "csrf_token": foreman_csrf,
            "draft_content_hash": draft3["content_hash"],
            "decision": "approved",
        },
    )
    assert foreman_resp.status_code == 403


def test_xss_escaping_across_views() -> None:
    app, store, _ = _make_test_app()
    xss = "<script>alert('xss')</script>"
    store.create_draft(
        draft_type="quote_request",
        payload={
            "caller_name": xss,
            "service_address": f"99 {xss} Ave",
            "project_summary": xss,
        },
        created_by_phone="+14165550123",
    )

    anon = TestClient(app)
    login_resp = anon.get("/app/login", params={"error": xss})
    assert login_resp.status_code == 200
    assert xss not in login_resp.text
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in login_resp.text

    client, _ = _login_client(app)
    drafts_resp = client.get("/app/drafts")
    assert drafts_resp.status_code == 200
    assert xss not in drafts_resp.text
    assert "&lt;script&gt;" in drafts_resp.text

    dossier_resp = client.get("/app/dossier", params={"address": xss})
    assert dossier_resp.status_code == 200
    assert xss not in dossier_resp.text
    assert "&lt;script&gt;" in dossier_resp.text


def test_jobs_documents_pdf_briefs_and_dossier_views() -> None:
    app, store, tool_ctx = _make_test_app()
    store.upsert_job(
        JobRecordModel(
            job_number="TLP-2026-07",
            work_type="chimney",
            contract_amount_net=8500.0,
            budgets=JobCardBudget(
                materials=1500.0,
                employee_labour=3000.0,
                subcontractors=1000.0,
                equipment_rentals=400.0,
                disposal_trucking=300.0,
                other_job_expenses=200.0,
            ),
            status="in_progress",
            scheduled_window="May 12-14",
            next_step="Deliver stone",
        )
    )
    store.create_draft(
        draft_type="receipt_expense",
        payload={
            "job_reference": "TLP-2026-07",
            "category": "materials",
            "total_amount": 1800.0,
            "vendor": "GTA Brick Supply",
        },
        created_by_phone="+14165550111",
    )

    office_principal = Principal(phone_e164="+14165550100", role="office")
    quote_res = generate_quote_document(
        tool_ctx,
        principal=office_principal,
        owner_name="Alice Homeowner",
        service_address="42 Oakview Ave, Toronto",
        phone="416-555-0199",
        email="alice@example.com",
        scope_of_work="Rebuild chimney stack above roofline",
    )
    wo_res = generate_work_order_document(
        tool_ctx,
        principal=office_principal,
        owner_name="Alice Homeowner",
        service_address="42 Oakview Ave, Toronto",
        primary_contact_phone="416-555-0199",
        email="alice@example.com",
        work_to_be_performed="Tear down 14 courses and re-lay brick",
        job_reference="TLP-2026-07",
    )

    client, csrf = _login_client(app, email="david@threelittlepigsmasonry.ca", name="David", role="owner")

    # Dashboard
    dash = client.get("/app/")
    assert dash.status_code == 200
    assert "Pending Office Review" in dash.text

    # Jobs (6-category table + Overrun badge on materials)
    jobs_resp = client.get("/app/jobs")
    assert jobs_resp.status_code == 200
    assert "TLP-2026-07" in jobs_resp.text
    for label in (
        "Materials",
        "Employee Labour",
        "Subcontractors",
        "Equipment Rentals",
        "Disposal &amp; Trucking",
        "Other Job Expenses",
    ):
        assert label in jobs_resp.text
    assert "Overrun" in jobs_resp.text

    # Documents list + print view + PDF fallback
    docs_resp = client.get("/app/documents")
    assert docs_resp.status_code == 200
    assert quote_res["draft_id"] in docs_resp.text
    assert wo_res["draft_id"] in docs_resp.text

    print_resp = client.get(f"/app/documents/{quote_res['draft_id']}/print")
    assert print_resp.status_code == 200
    assert "@page" in print_resp.text
    assert "@media print" in print_resp.text
    assert "Print / Save as PDF" in print_resp.text
    assert "Rebuild chimney stack above roofline" in print_resp.text

    # pdf_export helper degrades cleanly when weasyprint is absent
    wrapped = wrap_print_html("<html><body><h1>Test</h1></body></html>", title="TLP Test")
    assert "@page" in wrapped and "TLP Test" in wrapped
    pdf_or_none = render_pdf_bytes(wrapped)
    assert pdf_or_none is None or isinstance(pdf_or_none, bytes)

    pdf_route_resp = client.get(f"/app/documents/{quote_res['draft_id']}/print?format=pdf")
    assert pdf_route_resp.status_code == 200

    # Stage a new Cost-Free Work Order via form
    stage_resp = client.post(
        "/app/documents/stage",
        data={
            "csrf_token": csrf,
            "doc_kind": "work_order",
            "job_reference": "TLP-2026-08",
            "owner_name": "Bob Builder",
            "service_address": "88 Birch Rd, Toronto",
            "phone": "416-555-0888",
            "email": "bob@example.com",
            "work_to_be_performed": "Repoint front porch steps",
        },
        follow_redirects=False,
    )
    assert stage_resp.status_code == 303
    assert stage_resp.headers["location"].startswith("/app/documents/drf_")

    # Briefs (David / Barbara / Foreman views)
    assert "David Executive Daily Brief" in client.get("/app/briefs").text
    assert "Barbara Office Daily Brief" in client.get("/app/briefs?view=office").text
    assert "Foreman Crew Schedule" in client.get("/app/briefs?view=foreman").text

    # Dossier search
    dossier_resp = client.get("/app/dossier", params={"address": "42 Oakview Ave, Toronto"})
    assert dossier_resp.status_code == 200
    assert quote_res["draft_id"] in dossier_resp.text
    assert wo_res["draft_id"] in dossier_resp.text

    # Foreman role scoping: cost-free jobs, no priced quote print, no dossier, foreman-only brief
    foreman_client, _ = _login_client(
        app, email="foreman@threelittlepigsmasonry.ca", name="Mike", role="foreman"
    )
    f_jobs = foreman_client.get("/app/jobs")
    assert f_jobs.status_code == 200
    assert "Cost-free field view" in f_jobs.text
    assert "$8,500.00" not in f_jobs.text
    assert foreman_client.get(f"/app/documents/{quote_res['draft_id']}/print").status_code == 403
    assert foreman_client.get(f"/app/documents/{wo_res['draft_id']}/print").status_code == 200
    assert foreman_client.get("/app/dossier").status_code == 403
    f_brief = foreman_client.get("/app/briefs?view=owner")
    assert f_brief.status_code == 200
    assert "Foreman Crew Schedule" in f_brief.text
    assert "David Executive Daily Brief" not in f_brief.text
