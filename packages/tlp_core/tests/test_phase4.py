from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from tlp_core.connectors import (
    GmailConnector,
    JobberGraphQLClient,
    QboCanadaClient,
    TwilioRcsClient,
)
from tlp_core.models import JobCardBudget, JobRecordModel
from tlp_core.phase4_tools import (
    attach_customer_photo,
    book_estimate_visit,
    check_service_area_and_scope,
    crew_assign_job,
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


def test_two_stage_decision_router_preserves_raw_utterance_and_prunes_tools() -> None:
    raw = "Can you show me which invoices are overdue for 418 Oakwood Ave?"
    routed = route_with_decision_model(raw)
    assert routed.route == "invoicing"
    assert routed.raw_utterance == raw
    assert routed.escalate_to_office is False
    assert "invoices_list_status" in routed.allowed_tools
    assert len(routed.allowed_tools) <= 5

    ambiguous = route_with_decision_model("hi there")
    assert ambiguous.escalate_to_office is True
    assert ambiguous.raw_utterance == "hi there"


def test_customer_crew_invoice_estimate_and_daily_brief_tools() -> None:
    store = SurrealStore("mem://")
    try:
        store.upsert_worker("+14165550199", first_name="Marco", last_name="Rossi", email="marco@tlp.ca")
        ctx = TLPToolContext(store=store)

        assert check_service_area_and_scope("M4B 1B3", "Chimney repointing")["supported"] is True
        assert check_service_area_and_scope("90210", "Chimney repointing")["supported"] is False

        assert book_estimate_visit(
            ctx,
            caller_name="Sarah",
            caller_phone="+14165550182",
            service_address="418 Oakwood Ave",
            preferred_window="2026-05-06 AM",
            work_summary="Chimney repointing",
        )["ok"] is True
        assert send_customer_sms_link(ctx, customer_phone="+14165550182", message_body="Upload photos")["ok"] is True
        assert place_customer_callback(
            ctx,
            customer_phone="+14165550182",
            customer_name="Sarah",
            purpose="Estimate follow-up",
            scheduled_for="2026-05-07 10:00",
        )["ok"] is True
        assert log_after_hours_callback(ctx, caller_phone="+14165550182", caller_name="Sarah", reason="Leak")["ok"] is True

        # Toronto-date crew hours conflict detection
        now = datetime(2026, 12, 31, 15, 0, tzinfo=timezone.utc)
        h1 = log_crew_hours_draft(store, worker_phone="+14165550199", job_reference="TLP-1042", hours_reported=5.0, summary="Grinding", now_utc=now)
        assert h1["conflict_flagged"] is False
        h2 = log_crew_hours_draft(store, worker_phone="+14165550199", job_reference="TLP-1042", hours_reported=6.5, summary="Corrected hours", now_utc=now)
        assert h2["conflict_flagged"] is True
        assert h2["draft_id"] == h1["draft_id"]

        assign = crew_assign_job(ctx, worker_phone="+14165550199", job_reference="TLP-1042", work_date="2026-12-31", start_time="08:00")
        assert assign["ok"] is True
        my_jobs = list_my_jobs_today(
            ctx,
            worker_phone="+14165550199",
            assignments=[{"worker_phone": "+14165550199", "worker_name": "Marco Rossi", "work_date": "2026-12-31", "job_reference": "TLP-1042"}],
            now_utc=now,
        )
        assert len(my_jobs["assignments"]) == 1

        # Invoices, waste/variance analytics, photo linking, and estimate doc generator
        invoices = [
            {"invoice_number": "INV-1", "status": "overdue", "balance_due": 1200.0},
            {"invoice_number": "INV-2", "status": "paid", "balance_due": 0.0},
        ]
        assert invoices_list_status(invoices, overdue_only=True)["total_balance_due"] == 1200.0
        assert draft_invoice_reminder(ctx, invoice_number="INV-1", customer_email="a@b.ca", balance_due=1200.0, days_overdue=14)["ok"] is True

        jobs = [
            JobRecordModel(
                job_number="TLP-1042",
                budgets=JobCardBudget(materials=500.0, employee_labour=1000.0),
            )
        ]
        variance = reports_analyze_waste_and_variance(
            jobs,
            actuals_by_job={"TLP-1042": {"materials": 750.0}},
            receipts=[{"vendor": "HD", "image_sha256": "abc"}, {"vendor": "HD", "image_sha256": "abc"}],
            invoices=invoices,
        )
        assert variance["alert_count"] == 2
        assert variance["overdue_ar_total"] == 1200.0

        photo = attach_customer_photo(
            store,
            customer_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            photo_ref="twilio://MM999",
            uploaded_by="+14165550182",
        )
        assert photo["ok"] is True

        est = generate_estimate_document(
            ctx,
            customer_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            work_type="chimney",
            scope_notes="Repoint south face",
            photo_refs=["twilio://MM999"],
            historical_jobs=[
                {"job_number": "TLP-0900", "work_type": "chimney", "estimate_total": 2400.0},
                {"job_number": "TLP-0950", "work_type": "chimney", "estimate_total": 2800.0},
                {"job_number": "TLP-0960", "work_type": "parging", "estimate_total": 1200.0},
            ],
        )
        assert est["comparable_count"] == 2
        assert est["suggested_starting_total"] == 2600.0

        # Role-specific Daily Briefs expose strictly role-appropriate sections
        pending = store.list_drafts()
        foreman = generate_daily_brief("foreman", assignments=my_jobs["assignments"], pending_drafts=pending, invoices=invoices, variance_report=variance, brief_date="2026-12-31")
        david = generate_daily_brief("david", assignments=my_jobs["assignments"], pending_drafts=pending, invoices=invoices, variance_report=variance, brief_date="2026-12-31")
        barbara = generate_daily_brief("barbara", assignments=my_jobs["assignments"], pending_drafts=pending, invoices=invoices, variance_report=variance, brief_date="2026-12-31")
        assert "crew_assignments" in foreman and "overdue_ar_total" not in foreman
        assert david["overdue_ar_total"] == 1200.0 and "crew_assignments" not in david
        assert barbara["conflict_flagged_count"] >= 1
    finally:
        store.close()


def test_connectors_and_qbo_quota_circuit_breaker() -> None:
    store = SurrealStore("mem://")
    try:
        assert GmailConnector().is_configured is False
        assert JobberGraphQLClient().timesheets_write_supported is False
        rcs = TwilioRcsClient(account_sid="AC1", auth_token="tok", rcs_sender_id="tlp")
        assert rcs.build_send_payload(to_phone="+14165550182", body="Hi")["channel_preference"] == "rcs_with_sms_mms_fallback"

        qbo = QboCanadaClient(store, monthly_limit=100)
        assert qbo.can_issue_call("2026-12", purpose="background_sync") == (True, "normal")
        store.record_api_call("2026-12", "coreplus", 86)
        assert qbo.can_issue_call("2026-12", purpose="background_sync")[0] is False
        assert qbo.can_issue_call("2026-12", purpose="approved_write")[0] is True
        store.record_api_call("2026-12", "coreplus", 10)
        assert qbo.can_issue_call("2026-12", purpose="approved_write")[0] is True
        assert qbo.can_issue_call("2026-12", purpose="read")[0] is False
    finally:
        store.close()


def test_gmail_oauth_callback_and_office_review_endpoints() -> None:
    store = SurrealStore("mem://")
    try:
        draft = store.create_draft("quote_request", {"caller_name": "Sam"}, "+14165550182")
        cfg = WebhookSettings(
            oauth_state_secret="sec-123",
            office_token="ipad-secret",
            twilio_auth_token="tw",
            openai_webhook_secret="wh",
        )
        client = TestClient(create_app(settings=cfg, store=store))

        # Gmail OAuth callback
        gmail_state = sign_oauth_state("gmail", cfg.oauth_state_secret)
        assert client.get("/oauth/gmail/callback", params={"code": "g1", "state": gmail_state}).status_code == 200

        # Auth guard on office review UI/API
        assert client.get("/office/drafts").status_code == 401
        ok_list = client.get("/office/drafts", headers={"X-TLP-Office-Token": "ipad-secret"})
        assert ok_list.status_code == 200
        assert len(ok_list.json()["drafts"]) == 1

        # TOCTOU mismatch -> 409; valid hash -> 200 approved
        bad_dec = client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers={"X-TLP-Office-Token": "ipad-secret"},
            json={"expected_content_hash": "wrong", "new_state": "approved", "actor": "barbara"},
        )
        assert bad_dec.status_code == 409
        ok_dec = client.post(
            f"/office/drafts/{draft['draft_id']}/decision",
            headers={"X-TLP-Office-Token": "ipad-secret"},
            json={"expected_content_hash": draft["content_hash"], "new_state": "approved", "actor": "barbara"},
        )
        assert ok_dec.status_code == 200
        assert ok_dec.json()["draft"]["state"] == "approved"

        # Unset office token -> 503 closed by default
        closed_client = TestClient(create_app(settings=WebhookSettings(office_token=""), store=Store(":memory:")))
        assert closed_client.get("/office/drafts").status_code == 503
    finally:
        store.close()
