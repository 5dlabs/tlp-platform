from __future__ import annotations

from pathlib import Path

import pytest

from tlp_core.models import IntakeEvent, JobCardBudget, JobRecordModel
from tlp_core.surreal_store import SurrealStore, UNMAPPED_COA_CATEGORY


def test_surreal_store_no_ledger_post_methods() -> None:
    methods = [name for name in dir(SurrealStore) if not name.startswith("_")]
    for forbidden in ("post_to_qbo", "invoice", "ledger", "approve"):
        assert not any(forbidden in m.lower() for m in methods)


def test_surreal_store_jobs_workers_blocklist_and_intake() -> None:
    store = SurrealStore("mem://")
    try:
        job = JobRecordModel(
            job_number="2027-001",
            customer_id="cust_1",
            customer_phone_e164="416-555-0123",
            work_type="chimney_repoint",
            contract_amount_net=4500.0,
            budgets=JobCardBudget(materials=900.0, employee_labour=1800.0, subcontractors=500.0),
            status="scheduled",
        )
        store.upsert_job(job)
        fetched = store.get_job("2027-001")
        assert fetched is not None
        assert fetched.customer_phone_e164 == "+14165550123"
        assert fetched.budgets.materials == 900.0
        assert len(store.list_jobs()) == 1

        store.upsert_worker("+14165550199", "Marco", role="mason")
        assert store.get_active_worker("416-555-0199") is not None
        assert store.deactivate_worker("+14165550199") is True
        assert store.get_active_worker("+14165550199") is None

        store.block_number("+14165550666", reason="spam", blocked_by="barbara")
        assert store.is_blocked("+14165550666") is True
        assert store.unblock_number("+14165550666") is True
        assert store.is_blocked("+14165550666") is False

        ev = IntakeEvent(source="twilio_sms", external_id="SM999", caller_phone="+14165550199")
        k1, dup1 = store.record_intake_event(ev)
        k2, dup2 = store.record_intake_event(ev)
        assert dup1 is False
        assert dup2 is True
        assert k1 == k2
        assert store.has_intake_event("twilio_sms", "SM999") is True
    finally:
        store.close()


def test_surreal_store_draft_lifecycle_toctou_and_conflict_revisions() -> None:
    store = SurrealStore("mem://")
    try:
        d1 = store.create_draft(
            "crew_update",
            {"job": "TLP-1042", "hours": 4.0},
            "+14165550199",
            dedup_key="w1:2026-12-30:TLP-1042",
        )
        assert d1["state"] == "pending_office_review"
        assert d1["revisions"] == []

        # Dedup collision updates the existing draft row in place, forces conflict_flagged,
        # and retains all prior revisions so a stale approved hash fails TOCTOU.
        d2 = store.create_draft(
            "crew_update",
            {"job": "TLP-1042", "hours": 6.5},
            "+14165550199",
            dedup_key="w1:2026-12-30:TLP-1042",
        )
        assert d2["draft_id"] == d1["draft_id"]
        assert d2["state"] == "conflict_flagged"
        assert len(d2["revisions"]) == 1
        assert d2["revisions"][0]["payload"]["hours"] == 4.0

        # Invalid initial_state rejected (prevents bypassing review state machine)
        with pytest.raises(ValueError, match="Invalid initial_state"):
            store.create_draft("bill", {"x": 1}, "+14165550199", initial_state="posted")

        # Unauthorized role rejected on privileged transition (including omitted actor_role default!)
        with pytest.raises(PermissionError, match="not authorized"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d2["content_hash"],
                new_state="approved",
                actor="unknown_caller",
            )
        with pytest.raises(PermissionError, match="not authorized"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d2["content_hash"],
                new_state="approved",
                actor="marco",
                actor_role="crew",
            )

        # Stale hash (d1) rejected by TOCTOU mismatch
        with pytest.raises(ValueError, match="TOCTOU"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d1["content_hash"],
                new_state="approved",
                actor="david",
                actor_role="office",
            )

        # Office cannot transition to posting/posted (reserved for system_worker)
        with pytest.raises(PermissionError, match="not authorized"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d2["content_hash"],
                new_state="posting",
                actor="david",
                actor_role="office",
            )
        with pytest.raises(PermissionError, match="not authorized"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d2["content_hash"],
                new_state="posted",
                actor="david",
                actor_role="office",
            )

        # Illegal jump (conflict_flagged -> posted) rejected even for system_worker
        with pytest.raises(ValueError, match="Illegal draft state transition"):
            store.transition_draft(
                d2["draft_id"],
                expected_content_hash=d2["content_hash"],
                new_state="posted",
                actor="worker",
                actor_role="system_worker",
            )

        # Legal lifecycle on the updated draft: conflict_flagged -> approved -> posting -> posted
        approved = store.transition_draft(
            d2["draft_id"],
            expected_content_hash=d2["content_hash"],
            new_state="approved",
            actor="david",
            actor_role="office",
        )
        # Conflicting update against an already-approved draft MUST NOT mutate it; creates a separate conflict draft
        d3 = store.create_draft(
            "crew_update",
            {"job": "TLP-1042", "hours": 7.0},
            "+14165550199",
            dedup_key="w1:2026-12-30:TLP-1042",
        )
        assert d3["draft_id"] != d1["draft_id"]
        assert d3["state"] == "conflict_flagged"
        still_approved = store.get_draft(d1["draft_id"])
        assert still_approved is not None
        assert still_approved["state"] == "approved"
        assert still_approved["content_hash"] == approved["content_hash"]

        store.transition_draft(
            d1["draft_id"],
            expected_content_hash=approved["content_hash"],
            new_state="posting",
            actor="worker",
            actor_role="system_worker",
        )
        final = store.transition_draft(
            d1["draft_id"],
            expected_content_hash=approved["content_hash"],
            new_state="posted",
            actor="worker",
            actor_role="system_worker",
        )
        assert final["state"] == "posted"

        # Dedup collision against terminal 'posted' draft must NOT mutate it; creates/updates conflict draft
        d4 = store.create_draft(
            "crew_update",
            {"job": "TLP-1042", "hours": 8.0},
            "+14165550199",
            dedup_key="w1:2026-12-30:TLP-1042",
        )
        assert d4["draft_id"] != d1["draft_id"]
        assert d4["state"] == "conflict_flagged"
        assert store.get_draft(d1["draft_id"])["state"] == "posted"  # type: ignore[index]

        # Closed period hold path on a fresh draft
        d_hold = store.create_draft("crew_update", {"job": "TLP-1043", "hours": 2.0}, "+14165550199")
        held = store.transition_draft(
            d_hold["draft_id"],
            expected_content_hash=d_hold["content_hash"],
            new_state="blocked_closed_period",
            actor="david",
            actor_role="office",
        )
        assert held["state"] == "blocked_closed_period"
    finally:
        store.close()


def test_surreal_store_coa_oauth_lock_quota_audit_and_rag() -> None:
    store = SurrealStore("mem://")
    try:
        # CoA mapping + unmapped bucket
        store.map_coa_account("acct_500", "materials")
        assert store.resolve_coa_category("acct_500") == "materials"
        assert store.resolve_coa_category("acct_999") == UNMAPPED_COA_CATEGORY

        # Single-flight OAuth refresh lock
        assert store.acquire_refresh_lock("qbo", "pod_a", ttl_seconds=60, now=1000.0) is True
        assert store.acquire_refresh_lock("qbo", "pod_b", ttl_seconds=60, now=1010.0) is False
        assert store.release_refresh_lock("qbo", "pod_b") is False
        assert store.acquire_refresh_lock("qbo", "pod_b", ttl_seconds=60, now=1061.0) is True
        assert store.release_refresh_lock("qbo", "pod_b") is True

        # CorePlus quota circuit breakers (75% alert, 85% pause, 95% reserve)
        assert store.get_quota_status("2026-12").mode == "normal"
        assert store.record_api_call("2026-12", "coreplus", 375_000).mode == "alert"
        assert store.record_api_call("2026-12", "coreplus", 50_000).mode == "pause_background_sync"
        assert store.record_api_call("2026-12", "coreplus", 50_000).mode == "reserve_approved_writes_only"

        # Append-only audit_log enforced by SurrealQL DEFINE EVENT
        ev = store.append_audit("actor", "test.ev", "t1", {"ok": True})
        assert len(store.list_audit_events()) == 1
        with pytest.raises(Exception, match="append-only"):
            store._db.query("DELETE audit_log;").execute()
        with pytest.raises(Exception, match="append-only"):
            store._db.query(
                'UPDATE type::record("audit_log", $k) SET action = "tampered";',
                {"k": ev["audit_id"]},
            ).execute()

        # Vector RAG cosine search
        store.upsert_knowledge_doc("sop_chimney", "Chimney Policy", "Repointing SOP", [1.0, 0.0, 0.0], "sop")
        store.upsert_knowledge_doc("sop_area", "Service Area", "GTA coverage", [0.0, 1.0, 0.0], "area")
        hits = store.search_knowledge([0.9, 0.1, 0.0], top_k=1)
        assert hits[0]["doc_id"] == "sop_chimney"
        assert hits[0]["score"] > 0.9
    finally:
        store.close()


def test_surreal_store_surrealkv_persists_across_reopen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    kv_url = "surrealkv://./tlp.kv"
    s1 = SurrealStore(kv_url)
    s1.upsert_worker("+14165550199", first_name="Marco", last_name="Rossi", email="marco@tlp.ca", role="mason")
    s1.add_memory_items("sess_1", [{"role": "user", "content": "Hello"}])
    # Missing seed file logs warning and does not raise
    assert s1.seed_from_file(tmp_path / "missing.json") == {"workers": 0, "blocked": 0}
    s1.close()

    s2 = SurrealStore(kv_url)
    try:
        worker = s2.get_active_worker("+14165550199")
        assert worker is not None
        assert worker.name == "Marco Rossi"
        assert worker.first_name == "Marco"
        assert worker.last_name == "Rossi"
        assert worker.email == "marco@tlp.ca"
        assert len(s2.list_workers()) == 1
        assert s2.get_memory_items("sess_1") == [{"role": "user", "content": "Hello"}]
        assert s2.pop_memory_item("sess_1") == {"role": "user", "content": "Hello"}
        assert s2.get_memory_items("sess_1") == []
    finally:
        s2.close()
