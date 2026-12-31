from __future__ import annotations

from datetime import datetime, timezone
import math

import pytest
from fastapi.testclient import TestClient

from tlp_core.access import Principal, TOOL_ROLES, resolve_principal
from tlp_core.connectors import (
    GmailConnector,
    JobberGraphQLClient,
    QboCanadaClient,
    TwilioRcsClient,
)
from tlp_core.models import JobCardBudget, JobRecordModel
from tlp_core.phase4_tools import (
    OFFICE_TOOL_BUCKETS,
    attach_customer_photo,
    check_service_area_and_scope,
    crew_assign_job,
    crew_get_schedule,
    draft_invoice_reminder,
    generate_daily_brief,
    generate_estimate_document,
    invoices_list_status,
    list_my_jobs_today,
    log_after_hours_callback,
    log_crew_hours_draft,
    place_customer_callback,
    reports_analyze_waste_and_variance,
    route_with_decision_model,
    send_customer_sms_link,
)
from tlp_core.security import sign_oauth_state
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_webhooks.app import create_app
from tlp_webhooks.settings import WebhookSettings


def test_two_stage_decision_router_role_filtering_and_escalation() -> None:
    # Every bucket entry must exist in TOOL_ROLES (no phantom tools)
    for bucket_tools in OFFICE_TOOL_BUCKETS.values():
        for name in bucket_tools:
            assert name in TOOL_ROLES

    raw = "Can you show me which invoices are overdue for 418 Oakwood Ave?"
    office_routed = route_with_decision_model(raw, principal_role="office")
    assert office_routed.route == "invoicing"
    assert office_routed.raw_utterance == raw
    assert office_routed.escalate_to_office is False
    assert set(office_routed.allowed_tools) == {"invoices_list_status", "draft_invoice_reminder"}

    # Crew caller cannot access invoicing tools -> escalates with empty allowed_tools
    crew_routed = route_with_decision_model(raw, principal_role="crew")
    assert crew_routed.route == "escalate"
    assert crew_routed.escalate_to_office is True
    assert crew_routed.allowed_tools == ()
    assert crew_routed.raw_utterance == raw

    # Ambiguous utterance fails closed to escalate with ()
    ambiguous = route_with_decision_model("hi there", principal_role="owner")
    assert ambiguous.route == "escalate"
    assert ambiguous.escalate_to_office is True
    assert ambiguous.allowed_tools == ()
    assert ambiguous.raw_utterance == "hi there"


def test_phase4_tools_roles_persistence_hours_photos_and_briefs() -> None:
    store = SurrealStore("mem://")
    try:
        store.upsert_worker("+14165550199", first_name="Marco", last_name="Rossi", email="marco@tlp.ca", role="crew")
        store.upsert_worker("+14165550110", first_name="Frank", last_name="Foreman", email="frank@tlp.ca", role="foreman")
        store.upsert_worker("+14165550111", first_name="Barbara", last_name="Office", email="barb@tlp.ca", role="office")
        store.upsert_worker("+14165550112", first_name="David", last_name="Fritz", email="david@tlp.ca", role="owner")
        store.block_number("+14165550666", reason="spam")

        crew = resolve_principal(store, "+14165550199")
        foreman = resolve_principal(store, "+14165550110")
        office = resolve_principal(store, "+14165550111")
        owner = resolve_principal(store, "+14165550112")
        customer = resolve_principal(store, "+14165550182")
        assert crew is not None and crew.role == "crew"
        assert foreman is not None and foreman.role == "foreman"
        assert office is not None and office.role == "office"
        assert owner is not None and owner.role == "owner"
        assert customer is not None and customer.role == "customer"
        assert resolve_principal(store, "+14165550666") is None

        ctx = TLPToolContext(store=store, photo_upload_base_url="https://upload.tlp.ca/photos")

        assert check_service_area_and_scope("M4B 1B3", "Chimney repointing")["supported"] is True
        assert check_service_area_and_scope("90210", "Chimney repointing")["supported"] is False

        # Role enforcement: customer/crew blocked from office tools; foreman blocked from waste/variance
        assert send_customer_sms_link(ctx, principal=customer, customer_phone="+14165550182", message_body="Hi")["error"] == "forbidden"
        assert place_customer_callback(ctx, principal=crew, customer_phone="+14165550182", customer_name="S", purpose="P", scheduled_for="tomorrow")["error"] == "forbidden"
        assert reports_analyze_waste_and_variance(principal=foreman, jobs=[], actuals_by_job={})["error"] == "forbidden"

        # Blocked number enforcement & photo upload URL validation
        assert send_customer_sms_link(ctx, principal=office, customer_phone="+14165550666", message_body="Hi")["error"] == "blocked"
        assert place_customer_callback(ctx, principal=office, customer_phone="+14165550666", customer_name="Spam", purpose="P", scheduled_for="10:00")["error"] == "blocked"
        assert log_after_hours_callback(ctx, principal=Principal("+14165550666", "customer"), caller_name="Spam", reason="Leak")["error"] == "blocked"

        bad_url_ctx = TLPToolContext(store=store, photo_upload_base_url="http://insecure.example.com")
        assert send_customer_sms_link(bad_url_ctx, principal=office, customer_phone="+14165550182", message_body="Upload", include_photo_upload_link=True)["error"] == "photo_upload_not_configured"
        empty_url_ctx = TLPToolContext(store=store, photo_upload_base_url="")
        assert send_customer_sms_link(empty_url_ctx, principal=office, customer_phone="+14165550182", message_body="Upload", include_photo_upload_link=True)["error"] == "photo_upload_not_configured"

        # Valid customer/comms drafts
        assert send_customer_sms_link(ctx, principal=office, customer_phone="+14165550182", message_body="Upload photos", include_photo_upload_link=True)["ok"] is True
        cb = place_customer_callback(ctx, principal=office, customer_phone="+14165550182", customer_name="Sarah", purpose="Estimate follow-up", scheduled_for="2026-05-07 10:00")
        assert cb["ok"] is True
        assert store.get_draft(cb["draft_id"])["payload"]["recording_disclosure_required"] is True  # type: ignore[index]
        ah = log_after_hours_callback(ctx, principal=customer, caller_name="Sarah", reason="Leak")
        assert ah["ok"] is True
        ah_payload = store.get_draft(ah["draft_id"])["payload"]  # type: ignore[index]
        assert ah_payload["ai_disclosure_required"] is True and ah_payload["recording_disclosure_required"] is True

        # Toronto-date crew hours: conflict, approved protection, 3rd correction after posted, NaN/bounds
        now = datetime(2026, 12, 31, 15, 0, tzinfo=timezone.utc)
        assert log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=math.nan, summary="x", now_utc=now)["error"] == "invalid_hours"
        assert log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=25.0, summary="x", now_utc=now)["error"] == "invalid_hours"
        assert log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=-1.0, summary="x", now_utc=now)["error"] == "invalid_hours"

        h1 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=5.0, summary="Grinding", now_utc=now)
        assert h1["conflict_flagged"] is False
        h2 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=6.5, summary="Corrected hours", now_utc=now)
        assert h2["conflict_flagged"] is True and h2["draft_id"] == h1["draft_id"]

        # Approve h2, then collide -> separate conflict_flagged draft, approved draft untouched
        h2_doc = store.get_draft(h2["draft_id"])
        assert h2_doc is not None
        approved_h = store.transition_draft(
            h2["draft_id"],
            expected_content_hash=h2_doc["content_hash"],
            new_state="approved",
            actor="barbara",
            actor_role="office",
        )
        h3 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-1042", hours_reported=7.5, summary="Late fix", now_utc=now)
        assert h3["conflict_flagged"] is True and h3["draft_id"] != h2["draft_id"]
        untouched = store.get_draft(h2["draft_id"])
        assert untouched is not None and untouched["state"] == "approved"
        assert untouched["content_hash"] == approved_h["content_hash"]
        assert untouched["payload"]["hours_reported"] == 6.5

        # Post a fresh hours draft then send 2nd and 3rd corrections -> posted remains immutable
        p1 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-2000", hours_reported=4.0, summary="First", now_utc=now)
        p1_doc = store.get_draft(p1["draft_id"])
        assert p1_doc is not None
        store.transition_draft(p1["draft_id"], expected_content_hash=p1_doc["content_hash"], new_state="approved", actor="barbara", actor_role="office")
        store.transition_draft(p1["draft_id"], expected_content_hash=p1_doc["content_hash"], new_state="posting", actor="worker", actor_role="system_worker")
        store.transition_draft(p1["draft_id"], expected_content_hash=p1_doc["content_hash"], new_state="posted", actor="worker", actor_role="system_worker")
        p2 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-2000", hours_reported=5.0, summary="2nd", now_utc=now)
        p3 = log_crew_hours_draft(ctx, principal=crew, job_reference="TLP-2000", hours_reported=6.0, summary="3rd", now_utc=now)
        assert p2["draft_id"] != p1["draft_id"] and p2["conflict_flagged"] is True
        assert p3["draft_id"] != p1["draft_id"] and p3["conflict_flagged"] is True
        assert store.get_draft(p1["draft_id"])["state"] == "posted"  # type: ignore[index]

        # Store-backed schedule & fail-closed worker_phone filter
        assign = crew_assign_job(ctx, principal=foreman, worker_phone="+14165550199", job_reference="TLP-1042", work_date="2026-12-31", start_time="08:00")
        assert assign["ok"] is True
        sched = crew_get_schedule(ctx, principal=foreman, work_date="2026-12-31")
        assert len(sched["assignments"]) == 1 and sched["assignments"][0]["confirmed"] is False
        assert crew_get_schedule(ctx, principal=foreman, worker_phone="not-a-phone")["assignments"] == []
        my_jobs = list_my_jobs_today(ctx, principal=crew, now_utc=now)
        assert len(my_jobs["assignments"]) == 1 and my_jobs["assignments"][0]["worker_phone"] == "+14165550199"

        # Invoices, waste/variance analytics, photo address-key lookup, estimate comparables
        invoices = [
            {"invoice_number": "INV-1", "status": "overdue", "balance_due": 1200.0},
            {"invoice_number": "INV-2", "status": "paid", "balance_due": 0.0},
        ]
        assert invoices_list_status(principal=office, invoices=invoices, overdue_only=True)["total_balance_due"] == 1200.0
        assert draft_invoice_reminder(ctx, principal=office, invoice_number="INV-1", customer_email="a@b.ca", balance_due=1200.0, days_overdue=14)["ok"] is True

        jobs = [JobRecordModel(job_number="TLP-1042", budgets=JobCardBudget(materials=500.0, employee_labour=1000.0))]
        variance = reports_analyze_waste_and_variance(
            principal=owner,
            jobs=jobs,
            actuals_by_job={"TLP-1042": {"materials": 750.0}},
            receipts=[{"vendor": "HD", "image_sha256": "abc"}, {"vendor": "HD", "image_sha256": "abc"}],
            invoices=invoices,
        )
        assert variance["alert_count"] == 2 and variance["overdue_ar_total"] == 1200.0

        photo = attach_customer_photo(
            ctx,
            principal=crew,
            customer_name="Sarah Patel",
            service_address="418 Oakwood Ave.",
            photo_ref="twilio://MM999",
        )
        assert photo["ok"] is True

        est = generate_estimate_document(
            ctx,
            principal=office,
            customer_name="Sarah Patel",
            service_address="  418   OAKWOOD AVE  ",
            work_type="chimney",
            scope_notes="Repoint south face",
            historical_jobs=[
                {"job_number": "TLP-0900", "work_type": "chimney", "estimate_total": 2400.0},
                {"job_number": "TLP-0950", "work_type": "chimney", "estimate_total": 2800.0},
                {"job_number": "TLP-0955", "work_type": "chimney"},  # missing estimate_total -> skipped
                {"job_number": "TLP-0960", "work_type": "parging", "estimate_total": 1200.0},
            ],
        )
        assert est["photo_count"] == 1
        assert est["comparable_count"] == 2
        assert est["suggested_starting_total"] == 2600.0

        # Role-specific Daily Briefs (store-backed + unavailable financial marker)
        foreman_brief = generate_daily_brief(ctx, principal=foreman, brief_date="2026-12-31")
        assert foreman_brief["role"] == "foreman"
        assert "variance_alerts" not in foreman_brief
        assert not any(k.startswith("overdue_") for k in foreman_brief)

        barbara_brief = generate_daily_brief(ctx, principal=office, invoices=invoices, brief_date="2026-12-31")
        assert barbara_brief["role"] == "barbara" and barbara_brief["conflict_flagged_count"] >= 1

        david_brief = generate_daily_brief(ctx, principal=owner, invoices=invoices, variance_report=variance, brief_date="2026-12-31")
        assert david_brief["role"] == "david" and david_brief["overdue_ar_total"] == 1200.0

        david_no_qbo = generate_daily_brief(ctx, principal=owner, brief_date="2026-12-31")
        assert david_no_qbo["financials_source"] == "unavailable_until_qbo_connected"
        assert david_no_qbo["overdue_ar_total"] == 0.0
    finally:
        store.close()

    # SQLite store -> log_crew_hours_draft returns surreal_store_required
    sqlite_store = Store(":memory:")
    try:
        sqlite_store.upsert_worker("+14165550199", first_name="Marco", last_name="Rossi", role="crew")
        sqlite_ctx = TLPToolContext(store=sqlite_store)
        crew_p = resolve_principal(sqlite_store, "+14165550199")
        assert crew_p is not None
        assert log_crew_hours_draft(sqlite_ctx, principal=crew_p, job_reference="TLP-1", hours_reported=4.0, summary="work")["error"] == "surreal_store_required"
    finally:
        sqlite_store.close()


def test_connectors_and_qbo_quota_circuit_breaker_boundaries() -> None:
    store = SurrealStore("mem://")
    try:
        assert GmailConnector().is_configured is False
        assert JobberGraphQLClient().timesheets_write_supported is False
        rcs = TwilioRcsClient(account_sid="AC1", auth_token="tok", rcs_sender_id="tlp")
        assert rcs.build_send_payload(to_phone="+14165550182", body="Hi")["channel_preference"] == "rcs_with_sms_mms_fallback"

        with pytest.raises(ValueError, match="monthly_limit"):
            QboCanadaClient(store, monthly_limit=0)

        qbo = QboCanadaClient(store, monthly_limit=10_000)
        with pytest.raises(ValueError, match="Unsupported QBO call purpose"):
            qbo.can_issue_call("2026-12", purpose="sync")  # type: ignore[arg-type]

        # 74.99% -> normal
        store.record_api_call("2026-12", "coreplus", 7499)
        assert qbo.can_issue_call("2026-12", purpose="background_sync") == (True, "normal")

        # 75.00% -> alert (allowed)
        store.record_api_call("2026-12", "coreplus", 1)
        assert qbo.can_issue_call("2026-12", purpose="background_sync") == (True, "alert")

        # 85.00% -> pause_background_sync (background blocked, read & approved_write allowed)
        store.record_api_call("2026-12", "coreplus", 1000)
        assert qbo.can_issue_call("2026-12", purpose="background_sync") == (False, "pause_background_sync")
        assert qbo.can_issue_call("2026-12", purpose="read") == (True, "pause_background_sync")
        assert qbo.can_issue_call("2026-12", purpose="approved_write") == (True, "pause_background_sync")

        # 95.00% -> reserve_approved_writes_only (read blocked, approved_write allowed)
        store.record_api_call("2026-12", "coreplus", 1000)
        assert qbo.can_issue_call("2026-12", purpose="read") == (False, "reserve_approved_writes_only")
        assert qbo.can_issue_call("2026-12", purpose="approved_write") == (True, "reserve_approved_writes_only")

        # 100.00% -> hard_stop (all coreplus blocked; tier="core" still allowed)
        store.record_api_call("2026-12", "coreplus", 500)
        assert qbo.can_issue_call("2026-12", purpose="approved_write") == (False, "hard_stop")
        assert qbo.can_issue_call("2026-12", purpose="approved_write", tier="core") == (True, "core_unmetered")
    finally:
        store.close()


def test_gmail_oauth_callback_and_office_review_endpoints() -> None:
    store = SurrealStore("mem://")
    try:
        draft = store.create_draft("quote_request", {"caller_name": "Sam"}, "+14165550182")
        cfg = WebhookSettings(
            oauth_state_secret="sec-123",
            office_tokens="barbara:ipad-secret,david:david-secret",
            twilio_auth_token="tw",
            openai_webhook_secret="wh",
        )
        client = TestClient(create_app(settings=cfg, store=store))
        headers = {"X-TLP-Office-Token": "ipad-secret"}

        # Gmail OAuth callback
        gmail_state = sign_oauth_state("gmail", cfg.oauth_state_secret)
        assert client.get("/oauth/gmail/callback", params={"code": "g1", "state": gmail_state}).status_code == 200

        # Auth guard on office review UI/API
        assert client.get("/office/drafts").status_code == 401
        assert client.get("/office/drafts", headers={"X-TLP-Office-Token": "wrong"}).status_code == 401
        ok_list = client.get("/office/drafts", headers=headers)
        assert ok_list.status_code == 200 and len(ok_list.json()["drafts"]) == 1

        # Input validation & boundary rejections -> 422
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers={**headers, "Content-Type": "application/json"},
            content=b"{bad-json",
        ).status_code == 422
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json=[],
        ).status_code == 422
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": draft["content_hash"], "new_state": "bogus"},
        ).status_code == 422
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": draft["content_hash"], "new_state": "posted"},
        ).status_code == 422
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": draft["content_hash"], "new_state": "approved", "actor": "spoof"},
        ).status_code == 422

        # TOCTOU mismatch -> 409; valid hash -> 200 approved with token-derived actor "barbara"
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": "wrong", "new_state": "approved"},
        ).status_code == 409
        ok_dec = client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": draft["content_hash"], "new_state": "approved"},
        )
        assert ok_dec.status_code == 200
        assert ok_dec.json()["draft"]["state"] == "approved"
        audits = store.list_audit_events(limit=50)
        assert any(a["action"] == "draft.transition" and a["actor"] == "barbara" and a["target_id"] == draft["draft_id"] for a in audits)

        # Illegal transition after approved (approved -> rejected) -> 409
        assert client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers=headers,
            json={"expected_content_hash": draft["content_hash"], "new_state": "rejected"},
        ).status_code == 409

        # Unset office tokens -> 503 closed by default
        closed_store = Store(":memory:")
        try:
            closed_client = TestClient(create_app(settings=WebhookSettings(office_tokens=""), store=closed_store))
            assert closed_client.get("/office/drafts").status_code == 503
        finally:
            closed_store.close()

        # SQLite store with valid token -> 200 with drafts on GET, 503 on POST /decision
        sqlite_store = Store(":memory:")
        try:
            sq_draft = sqlite_store.create_draft("quote_request", {"caller_name": "Pat"}, "+14165550182")
            sq_client = TestClient(create_app(settings=cfg, store=sqlite_store))
            sq_list = sq_client.get("/office/drafts", headers=headers)
            assert sq_list.status_code == 200 and len(sq_list.json()["drafts"]) == 1
            sq_dec = sq_client.post(
                f"/office/drafts/{sq_draft.draft_id}/decision",
                headers=headers,
                json={"expected_content_hash": sq_draft.content_hash, "new_state": "approved"},
            )
            assert sq_dec.status_code == 503
        finally:
            sqlite_store.close()
    finally:
        store.close()
