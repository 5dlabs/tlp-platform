from __future__ import annotations

import json

import pytest

from tlp_core.access import Principal
from tlp_core.store import Store
from tlp_core.subcontractor_dispatch import (
    build_subcontractor_job_packet,
    scrub_cost_and_margin_text,
)
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext, _draft_attr

ADMIN = Principal(phone_e164="+14165550000", role="admin")
OWNER = Principal(phone_e164="+14165550001", role="owner")
OFFICE = Principal(phone_e164="+14165550002", role="office")
FOREMAN = Principal(phone_e164="+14165550003", role="foreman")
CREW = Principal(phone_e164="+14165550004", role="crew")
MASON = Principal(phone_e164="+14165550005", role="mason")
CUSTOMER = Principal(phone_e164="+14165550006", role="customer")


@pytest.mark.parametrize("principal", [CREW, MASON, CUSTOMER])
def test_subcontractor_packet_rejects_unauthorized_roles(principal: Principal) -> None:
    store = Store(":memory:")
    try:
        ctx = TLPToolContext(store=store)
        res = build_subcontractor_job_packet(
            ctx,
            principal=principal,
            job_number="J-200",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            primary_contact_phone="+14165550182",
            owner_email="sarah@example.com",
            work_to_be_performed="Repoint chimney north face",
            sub_name="Tony Masonry",
            sub_phone="+14165550999",
        )
        assert res == {"ok": False, "error": "forbidden"}
    finally:
        store.close()


@pytest.mark.parametrize("principal", [FOREMAN, OFFICE, OWNER, ADMIN])
def test_subcontractor_packet_allows_authorized_roles_and_isolates_single_job(
    principal: Principal,
) -> None:
    store = SurrealStore("mem://")
    try:
        # Seed other jobs in store to verify zero leakage into the subcontractor packet.
        store.create_draft(
            draft_type="contract_document",
            payload={
                "contract_number": "C-999",
                "owner_name": "Other Client",
                "service_address": "999 Secret Rd",
                "subtotal": 12500.0,
                "margin": 0.35,
            },
            created_by_phone=OFFICE.phone_e164,
            audit_actor=OFFICE.phone_e164,
            audit_action="test.seed_other_job",
        )
        store.create_draft(
            draft_type="deficiency_record",
            payload={
                "job_number": "J-DEF-888",
                "issue": "Efflorescence on west wall",
            },
            created_by_phone=OFFICE.phone_e164,
            audit_actor=OFFICE.phone_e164,
            audit_action="test.seed_deficiency",
        )

        ctx = TLPToolContext(store=store)
        res = build_subcontractor_job_packet(
            ctx,
            principal=principal,
            job_number="j-418",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave, Toronto",
            primary_contact_phone="+14165550182",
            owner_email="sarah@example.com",
            work_to_be_performed=(
                "Repoint chimney north face with Type N mortar. "
                "Contract value $4,850.00 with 32% margin and sub rate $1,900."
            ),
            sub_name="Tony Masonry",
            sub_phone="416-555-0999",
            sub_email="tony@tonymasonry.ca",
            photo_refs=[
                "https://photos.example.com/j418-north.jpg",
                "https://photos.example.com/j418-crown.jpg",
                "https://photos.example.com/j418-north.jpg",
            ],
        )

        assert res["ok"] is True
        assert res["work_order_draft_id"].startswith("drf_")
        assert res["dispatch_draft_id"].startswith("drf_")
        assert res["work_order_draft_id"] != res["dispatch_draft_id"]
        assert res["sub_name"] == "Tony Masonry"
        assert res["sub_phone"] == "+14165550999"
        assert res["job_number"] == "J-418"
        assert res["single_job_isolated"] is True
        assert res["cost_free"] is True

        wo_draft = store.get_draft(res["work_order_draft_id"])
        dispatch_draft = store.get_draft(res["dispatch_draft_id"])
        assert wo_draft is not None
        assert dispatch_draft is not None
        assert _draft_attr(wo_draft, "draft_type") == "work_order"
        assert _draft_attr(wo_draft, "state") == "pending_office_review"
        assert _draft_attr(dispatch_draft, "draft_type") == "customer_email"
        assert _draft_attr(dispatch_draft, "state") == "pending_office_review"

        wo_blob = json.dumps(_draft_attr(wo_draft, "payload")).lower()
        dispatch_blob = json.dumps(_draft_attr(dispatch_draft, "payload")).lower()
        for blob in (wo_blob, dispatch_blob):
            assert "$" not in blob
            assert "4,850" not in blob
            assert "1,900" not in blob
            assert "margin" not in blob
            assert "sub rate" not in blob
            assert "c-999" not in blob
            assert "999 secret rd" not in blob
            assert "j-def-888" not in blob

        dispatch_payload = _draft_attr(dispatch_draft, "payload")
        assert dispatch_payload["to_name"] == "Tony Masonry"
        assert dispatch_payload["to_phone"] == "+14165550999"
        assert dispatch_payload["to_email"] == "tony@tonymasonry.ca"
        assert dispatch_payload["photo_refs"] == [
            "https://photos.example.com/j418-north.jpg",
            "https://photos.example.com/j418-crown.jpg",
        ]
        assert dispatch_payload["single_job_isolated"] is True
        assert dispatch_payload["cost_free"] is True
    finally:
        store.close()


def test_subcontractor_packet_sms_fallback_and_sqlite_store_and_blocked_phone() -> None:
    store = Store(":memory:")
    try:
        ctx = TLPToolContext(store=store)
        res = build_subcontractor_job_packet(
            ctx,
            principal=FOREMAN,
            job_number="J-505",
            owner_name="Alex Chen",
            service_address="505 Bloor St W",
            primary_contact_phone="+14165550111",
            owner_email="alex@example.com",
            work_to_be_performed="Rebuild front brick steps; budget $2,200, cost $1,100",
            sub_name="Marco Stone",
            sub_phone="+14165550777",
            sub_email="",
            photo_refs=["https://photos.example.com/j505-steps.jpg"],
        )
        assert res["ok"] is True
        dispatch_draft = store.get_draft(res["dispatch_draft_id"])
        assert dispatch_draft is not None
        assert dispatch_draft.draft_type == "sms_outbound"
        assert dispatch_draft.state == "pending_office_review"
        assert "$" not in dispatch_draft.payload["message_body"]
        assert "budget" not in dispatch_draft.payload["message_body"].lower()
        assert "cost" not in dispatch_draft.payload["message_body"].lower()

        # Blocked subcontractor phone must be rejected.
        store.block_number("+14165550888", reason="Do not dispatch", blocked_by="office")
        blocked_res = build_subcontractor_job_packet(
            ctx,
            principal=OFFICE,
            job_number="J-506",
            owner_name="Alex Chen",
            service_address="505 Bloor St W",
            primary_contact_phone="+14165550111",
            owner_email="alex@example.com",
            work_to_be_performed="Parging repair",
            sub_name="Blocked Sub",
            sub_phone="+14165550888",
        )
        assert blocked_res == {"ok": False, "error": "blocked"}

        # Invalid phone rejected.
        bad_phone = build_subcontractor_job_packet(
            ctx,
            principal=OFFICE,
            job_number="J-507",
            owner_name="Alex Chen",
            service_address="505 Bloor St W",
            primary_contact_phone="+14165550111",
            owner_email="alex@example.com",
            work_to_be_performed="Parging repair",
            sub_name="Bad Phone Sub",
            sub_phone="not-a-phone",
        )
        assert bad_phone == {"ok": False, "error": "invalid_phone"}
    finally:
        store.close()


def test_scrub_cost_and_margin_text() -> None:
    raw = "Chimney cap repair — price: $3,400.50 (margin 40%, profit $1,360, sub-rate $1,200)"
    cleaned = scrub_cost_and_margin_text(raw)
    assert "$" not in cleaned
    assert "3,400" not in cleaned
    assert "1,360" not in cleaned
    assert "1,200" not in cleaned
    assert "margin" not in cleaned.lower()
    assert "profit" not in cleaned.lower()
    assert "price" not in cleaned.lower()
    assert "Chimney cap repair" in cleaned
