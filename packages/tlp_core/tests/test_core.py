from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tlp_core.models import IntakeEvent, JobStatusSummary
from tlp_core.security import (
    MAX_WEBHOOK_BYTES,
    PayloadTooLargeError,
    check_raw_body_size,
    compute_twilio_signature,
    normalize_phone_e164,
    sign_oauth_state,
    verify_oauth_state,
    verify_twilio_signature,
)
from tlp_core.store import Store, compute_content_hash
from tlp_core.tools import (
    TOOL_NAMES,
    TLPToolContext,
    check_availability,
    create_quote_request,
    log_crew_update_draft,
    lookup_job_status,
    request_office_transfer,
)


def _make_ctx() -> TLPToolContext:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    return TLPToolContext(store=store, office_transfer_target="tel:+14165550100")


def test_tool_names_contract_and_no_ledger_post_methods() -> None:
    assert TOOL_NAMES == (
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
    store_methods = [name for name in dir(Store) if not name.startswith("_")]
    for forbidden in ("post", "approve", "invoice", "ledger", "qbo"):
        assert not any(forbidden in method.lower() for method in store_methods)

    job_fields = set(JobStatusSummary.model_fields.keys())
    for forbidden_field in ("cost", "subcontractor_cost", "rate", "margin", "price", "invoice"):
        assert forbidden_field not in job_fields


def test_create_quote_request_persists_draft_and_audit_atomically() -> None:
    ctx = _make_ctx()
    result = create_quote_request(
        ctx,
        caller_name="Alex Homeowner",
        caller_phone="(416) 555-0123",
        service_address="123 Brick Lane, Toronto",
        project_summary="Chimney crown repair and tuckpointing",
        preferred_window="Next Tuesday morning",
    )
    assert result["ok"] is True
    assert result["state"] == "pending_office_review"

    draft = ctx.store.get_draft(result["draft_id"])
    assert draft is not None
    assert draft.draft_type == "quote_request"
    assert draft.created_by_phone == "+14165550123"
    assert draft.content_hash == compute_content_hash(draft.payload)

    audits = ctx.store.list_audit_events()
    assert len(audits) == 1
    assert audits[0].action == "tool.create_quote_request"
    assert audits[0].target_id == result["draft_id"]


def test_audit_log_is_append_only_via_sqlite_triggers() -> None:
    store = Store(":memory:")
    ev = store.append_audit("actor", "test.action", "target", {"k": "v"})

    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store._conn.execute("UPDATE audit_log SET action = 'tampered' WHERE id = ?", (ev.id,))

    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store._conn.execute("DELETE FROM audit_log WHERE id = ?", (ev.id,))


def test_check_availability_and_lookup_job_status_ownership() -> None:
    ctx = _make_ctx()
    avail = check_availability(ctx, date_hint="2026-05-05")
    assert avail["ok"] is True
    assert len(avail["slots"]) == 2

    # Matching owner phone succeeds
    found = lookup_job_status(ctx, job_reference="tlp-1042", caller_phone="+14165550123")
    assert found["ok"] is True
    assert found["job"]["job_reference"] == "TLP-1042"
    assert "cost" not in found["job"]

    # Non-owner phone gets identical job_not_found response (no enumeration oracle)
    wrong_owner = lookup_job_status(ctx, job_reference="TLP-1042", caller_phone="+14165559999")
    assert wrong_owner == {
        "ok": False,
        "error": "job_not_found",
        "message": "No matching job was found for that reference.",
    }

    missing = lookup_job_status(ctx, job_reference="TLP-9999", caller_phone="+14165550123")
    assert missing == wrong_owner

    audits = ctx.store.list_audit_events()
    mismatch_audit = [a for a in audits if a.details.get("reason") == "phone_mismatch"]
    assert len(mismatch_audit) == 1


def test_log_crew_update_draft_enforces_worker_allowlist_and_deactivation() -> None:
    ctx = _make_ctx()
    denied = log_crew_update_draft(
        ctx,
        worker_phone="+14165559999",
        job_reference="TLP-1042",
        summary="Finished chimney cap",
        hours_reported=4.5,
    )
    assert denied["ok"] is False
    assert denied["error"] == "unauthorized_worker"

    allowed = log_crew_update_draft(
        ctx,
        worker_phone="416-555-0199",
        job_reference="tlp-1042",
        summary="Repointed east chimney face",
        hours_reported=6.0,
        materials_note="3 bags Type N mortar",
    )
    assert allowed["ok"] is True
    assert allowed["state"] == "pending_office_review"
    assert allowed["worker_name"] == "Marco"

    assert ctx.store.deactivate_worker("+14165550199") is True
    after_deact = log_crew_update_draft(
        ctx,
        worker_phone="+14165550199",
        job_reference="TLP-1042",
        summary="Another update",
    )
    assert after_deact["ok"] is False
    assert after_deact["error"] == "unauthorized_worker"


def test_block_unblock_and_seed_from_file(tmp_path: Path) -> None:
    store = Store(":memory:")
    assert store.is_blocked("+14165550000") is False
    store.block_number("416-555-0000", reason="robocall", blocked_by="barbara")
    assert store.is_blocked("+14165550000") is True
    assert store.unblock_number("+14165550000") is True
    assert store.is_blocked("+14165550000") is False

    seed_file = tmp_path / "seed.json"
    seed_file.write_text(
        json.dumps(
            {
                "workers": [{"phone": "416-555-0199", "name": "Marco", "role": "mason"}],
                "blocked": [{"phone": "+14165550666", "reason": "spam"}],
            }
        ),
        encoding="utf-8",
    )
    counts = store.seed_from_file(seed_file)
    assert counts == {"workers": 1, "blocked": 1}
    assert store.get_active_worker("+14165550199") is not None
    assert store.is_blocked("+14165550666") is True
    # Missing seed file warns and returns zeros instead of crashing fresh PVC startup
    assert store.seed_from_file(tmp_path / "does-not-exist.json") == {"workers": 0, "blocked": 0}


def test_admin_slash_commands_and_worker_directory_fields() -> None:
    from tlp_core.admin_commands import handle_admin_slash_command

    store = Store(":memory:")
    admin_phones = {"+14165550100"}

    # Non-admin denied and audited
    denied = handle_admin_slash_command(
        store, "+14165559999", "/user add +14165550188 Evil Guy evil@x.com crew", admin_phones=admin_phones
    )
    assert denied["handled"] is True and denied["ok"] is False
    assert denied["error"] == "unauthorized_admin"

    # Admin adds, lists, disables, removes worker and manages blocklist
    added = handle_admin_slash_command(
        store,
        "+14165550100",
        "/user add +14165550188 Sam Stone sam@tlp.ca crew",
        admin_phones=admin_phones,
    )
    assert added["ok"] is True
    assert added["worker"]["first_name"] == "Sam"
    assert added["worker"]["last_name"] == "Stone"
    assert added["worker"]["email"] == "sam@tlp.ca"

    listed = handle_admin_slash_command(store, "+14165550100", "/user list", admin_phones=admin_phones)
    assert len(listed["workers"]) == 1

    assert handle_admin_slash_command(store, "+14165550100", "/user disable +14165550188", admin_phones=admin_phones)["ok"] is True
    assert store.get_active_worker("+14165550188") is None

    assert handle_admin_slash_command(store, "+14165550100", "/user remove +14165550188", admin_phones=admin_phones)["ok"] is True
    assert store.list_workers(include_inactive=True) == []

    assert handle_admin_slash_command(store, "+14165550100", "/block +14165550666 spam", admin_phones=admin_phones)["ok"] is True
    assert store.is_blocked("+14165550666") is True
    # Blocked admin, invalid phone, misparsed role-as-email, invalid role, and self-block are rejected
    assert handle_admin_slash_command(store, "+14165550100", "/block +14165550100 self", admin_phones=admin_phones)["error"] == "cannot_block_admin"
    assert handle_admin_slash_command(store, "+14165550100", "/user add abc Sam Stone", admin_phones=admin_phones)["error"] == "invalid_phone"
    assert handle_admin_slash_command(store, "+14165550100", "/user add +14165550123 Joe Doe admin", admin_phones=admin_phones)["error"] == "invalid_email"
    assert handle_admin_slash_command(store, "+14165550100", "/user add +14165550123 Joe Doe joe@tlp.ca supergod", admin_phones=admin_phones)["error"] == "invalid_role"
    assert handle_admin_slash_command(store, "+14165550100", "/user add +14165550124 Frank Foreman frank@tlp.ca foreman", admin_phones=admin_phones)["ok"] is True
    assert handle_admin_slash_command(store, "+14165550100", "/user add +14165550125 David Owner david@tlp.ca owner", admin_phones=admin_phones)["ok"] is True
    store.block_number("+14165550100", reason="compromised")
    assert handle_admin_slash_command(store, "+14165550100", "/user list", admin_phones=admin_phones)["error"] == "unauthorized_admin"
    store.unblock_number("+14165550100")
    assert handle_admin_slash_command(store, "+14165550100", "/unblock +14165550666", admin_phones=admin_phones)["ok"] is True
    assert store.is_blocked("+14165550666") is False


def test_request_office_transfer_logs_summary() -> None:
    ctx = _make_ctx()
    result = request_office_transfer(
        ctx,
        caller_phone="+14165550144",
        caller_name="Jordan",
        reason="Active water leak around flashing",
        urgency="urgent",
    )
    assert result["ok"] is True
    assert result["target_uri"] == "tel:+14165550100"
    draft = ctx.store.get_draft(result["transfer_id"])
    assert draft is not None
    assert draft.draft_type == "office_transfer"


def test_intake_event_idempotency_and_has_intake_event() -> None:
    store = Store(":memory:")
    assert store.has_intake_event("twilio_sms", "SM1234567890") is False
    event = IntakeEvent(
        source="twilio_sms",
        external_id="SM1234567890",
        caller_phone="4165550199",
        payload={"Body": "Done on site"},
    )
    first_id, first_dup = store.record_intake_event(event)
    second_id, second_dup = store.record_intake_event(event)
    assert first_dup is False
    assert second_dup is True
    assert first_id == second_id
    assert store.has_intake_event("twilio_sms", "SM1234567890") is True


def test_twilio_repeated_keys_signing() -> None:
    url = "https://mycompany.com/myapp"
    # Repeated form keys: Twilio signs every unique sorted value per sorted key
    pairs_a = [("Tag", "b"), ("Tag", "a"), ("Body", "hi")]
    pairs_b = [("Body", "hi"), ("Tag", "a"), ("Tag", "b")]
    sig_a = compute_twilio_signature(url, pairs_a, "secret")
    assert sig_a == compute_twilio_signature(url, pairs_b, "secret")
    assert sig_a != compute_twilio_signature(url, dict(pairs_a), "secret")


def test_twilio_signature_oauth_state_non_ascii_and_body_cap() -> None:
    url = "https://portal.threelittlepigsmasonry.ca/webhooks/twilio/sms"
    params = {"From": "+14165550199", "Body": "Hello", "MessageSid": "SM123"}
    token = "test-twilio-token"
    sig = compute_twilio_signature(url, params, token)

    assert verify_twilio_signature(url, params, sig, token) is True
    assert verify_twilio_signature(url, params, "bad-sig", token) is False
    assert verify_twilio_signature(url, params, None, token) is False
    assert verify_twilio_signature(url, params, "\xff\xfeé", token) is False

    secret = "oauth-test-secret"
    state = sign_oauth_state("jobber", secret, ttl_seconds=60, now=1_700_000_000)
    assert verify_oauth_state(state, "jobber", secret, now=1_700_000_030) is True
    assert verify_oauth_state(state, "qbo", secret, now=1_700_000_030) is False
    assert verify_oauth_state(state, "jobber", secret, now=1_700_000_061) is False
    assert verify_oauth_state(state + "tamper", "jobber", secret, now=1_700_000_030) is False
    assert verify_oauth_state("jobber.9999999999.nonce.é", "jobber", secret, now=1_700_000_030) is False

    assert normalize_phone_e164("416-555-0199") == "+14165550199"
    assert normalize_phone_e164("416-555-0199 ext 123") == "+14165550199"
    assert normalize_phone_e164("555-0199") == ""
    assert normalize_phone_e164("+44 20 7946 0958") == "+442079460958"
    assert normalize_phone_e164("") == ""
    check_raw_body_size(b"x" * MAX_WEBHOOK_BYTES)
    with pytest.raises(PayloadTooLargeError):
        check_raw_body_size(b"x" * (MAX_WEBHOOK_BYTES + 1))
