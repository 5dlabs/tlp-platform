from __future__ import annotations

from datetime import datetime, timezone

from tlp_core.access import Principal
from tlp_core.documents import (
    TLP_EMAIL,
    TLP_HST_NUMBER,
    TLP_LEGAL_ENTITY,
    generate_contract_document,
    generate_invoice_document,
    generate_letterhead_document,
    generate_quote_document,
    generate_receipt_document,
    generate_work_order_document,
)
from tlp_core.ops_tools import (
    address_get_dossier,
    dispatch_check_readiness,
    equipment_maintenance_status,
    holdbacks_list_status,
    leads_list_seasonal_callbacks,
    leads_list_unanswered,
    materials_lookup_job_spec,
    quotes_list_stale_and_close_rate,
    tax_estimate_net_hst,
    vendors_find_preferred,
    warranty_list_and_log_deficiency,
)
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext

OFFICE = Principal(phone_e164="+14165550002", role="office")
OWNER = Principal(phone_e164="+14165550001", role="owner")
FOREMAN = Principal(phone_e164="+14165550003", role="foreman")
CREW = Principal(phone_e164="+14165550004", role="crew")


def test_six_branded_documents_math_branding_and_rbac() -> None:
    store = SurrealStore("mem://")
    try:
        ctx = TLPToolContext(store=store)

        # 1. Quote: RBAC + branded HTML + 2-page support
        assert generate_quote_document(
            ctx,
            principal=CREW,
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            scope_of_work="Chimney repointing",
        ) == {"ok": False, "error": "forbidden"}

        q = generate_quote_document(
            ctx,
            principal=OFFICE,
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            scope_of_work="Chimney repointing and crown cap repair",
            pages=2,
        )
        assert q["ok"] is True
        assert q["pages"] == 2
        assert TLP_LEGAL_ENTITY in q["html"]
        assert TLP_EMAIL in q["html"]

        # 2. Contract: deposit > total rejected; valid contract includes HST & Addendum
        bad_c = generate_contract_document(
            ctx,
            principal=OFFICE,
            contract_number="C-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            scope_of_work="Chimney repointing",
            subtotal=1000.0,
            deposit_amount=5000.0,
        )
        assert bad_c == {"ok": False, "error": "deposit_exceeds_total"}

        c = generate_contract_document(
            ctx,
            principal=OFFICE,
            contract_number="C-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            scope_of_work="Chimney repointing",
            subtotal=2000.0,
            deposit_amount=500.0,
        )
        assert c["ok"] is True
        assert c["hst_amount"] == 260.0
        assert c["total"] == 2260.0
        assert c["completion_balance"] == 1760.0
        assert TLP_HST_NUMBER in c["html"]
        assert "ADDENDUM" in c["html"]

        # 3. Work Order: foreman allowed, strictly cost-free, fixes cocomm typo
        wo = generate_work_order_document(
            ctx,
            principal=FOREMAN,
            job_reference="J-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            primary_contact_phone="+14165550182",
            email="sarah@example.com",
            work_to_be_performed="Repoint chimney north face; Type N mortar, red clay brick",
        )
        assert wo["ok"] is True
        assert "$" not in wo["html"]
        assert "cocomm" not in wo["html"].lower()
        assert "margin" not in wo["html"].lower()
        assert TLP_EMAIL in wo["html"]

        # 4. Invoice: deterministic line-item Subtotal + 13% HST + Total
        inv = generate_invoice_document(
            ctx,
            principal=OFFICE,
            invoice_number="INV-100",
            contract_number="C-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            line_items=[
                {"description": "Chimney repointing", "cost": 2000.0},
                {"description": "Crown cap", "cost": 500.0},
            ],
        )
        assert inv["ok"] is True
        assert inv["subtotal"] == 2500.0
        assert inv["hst_amount"] == 325.0
        assert inv["total"] == 2825.0

        # 5. Receipt: running balance & overpayment rejection
        bad_r = generate_receipt_document(
            ctx,
            principal=OFFICE,
            receipt_number="RCP-100",
            contract_number="C-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            project_total_tax_included=2260.0,
            previous_payments=500.0,
            current_payment=2000.0,
            payment_method="e-Transfer",
        )
        assert bad_r == {"ok": False, "error": "overpayment_detected"}

        rcp = generate_receipt_document(
            ctx,
            principal=OFFICE,
            receipt_number="RCP-100",
            contract_number="C-100",
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave",
            phone="+14165550182",
            email="sarah@example.com",
            project_total_tax_included=2260.0,
            previous_payments=500.0,
            current_payment=1760.0,
            payment_method="e-Transfer",
        )
        assert rcp["ok"] is True
        assert rcp["previous_balance_due"] == 1760.0
        assert rcp["remaining_balance"] == 0.0

        # 6. Letterhead
        lh = generate_letterhead_document(
            ctx,
            principal=OFFICE,
            recipient_name="Sarah Patel",
            subject="Warranty Confirmation",
            body="Your chimney repair carries a 5-year workmanship warranty.",
            service_address="418 Oakwood Ave",
        )
        assert lh["ok"] is True
        assert "Warranty Confirmation" in lh["html"]
    finally:
        store.close()


def test_christine_eleven_ops_and_executive_tools() -> None:
    store = SurrealStore("mem://")
    try:
        ctx = TLPToolContext(store=store)
        now = datetime(2026, 5, 15, 16, 0, tzinfo=timezone.utc)

        # 1. Unanswered leads > 24h
        unanswered = leads_list_unanswered(
            principal=OFFICE,
            leads=[
                {"lead_id": "L1", "customer_name": "A", "received_at": "2026-05-14T10:00:00Z", "responded": False},
                {"lead_id": "L2", "customer_name": "B", "received_at": "2026-05-15T12:00:00Z", "responded": False},
                {"lead_id": "L3", "customer_name": "C", "received_at": "2026-05-10T10:00:00Z", "responded": True},
            ],
            since_hours=24,
            now_utc=now,
        )
        assert unanswered["ok"] is True
        assert unanswered["count"] == 1
        assert unanswered["unanswered_leads"][0]["lead_id"] == "L1"

        # 2. Stale quotes + close rate by estimator
        q_res = quotes_list_stale_and_close_rate(
            principal=OFFICE,
            quotes=[
                {"quote_id": "Q1", "estimator": "DF", "status": "won"},
                {"quote_id": "Q2", "estimator": "DF", "status": "lost"},
                {"quote_id": "Q3", "estimator": "DF", "status": "open", "sent_at": "2026-05-01T12:00:00Z", "amount": 4200},
                {"quote_id": "Q4", "estimator": "CA", "status": "won"},
            ],
            older_than_days=7,
            now_utc=now,
        )
        assert q_res["stale_count"] == 1
        assert q_res["stale_quotes"][0]["quote_id"] == "Q3"
        assert q_res["overall_close_rate_pct"] == 66.7
        assert q_res["by_estimator"]["DF"]["close_rate_pct"] == 50.0
        assert q_res["by_estimator"]["CA"]["close_rate_pct"] == 100.0

        # 3. Seasonal callbacks
        cb = leads_list_seasonal_callbacks(
            principal=OFFICE,
            leads=[
                {"lead_id": "S1", "customer_name": "Spring", "callback_date": "2026-05-01", "status": "deferred"},
                {"lead_id": "S2", "customer_name": "Fall", "callback_date": "2026-09-01", "status": "deferred"},
            ],
            target_date="2026-05-15",
        )
        assert cb["count"] == 1
        assert cb["callbacks"][0]["lead_id"] == "S1"

        # 4. Materials lookup + yard stock
        mat = materials_lookup_job_spec(
            principal=FOREMAN,
            job_specs=[
                {
                    "job_number": "J-418",
                    "service_address": "418 Oakwood Ave.",
                    "stone_type": "Credit Valley",
                    "colour": "Grey",
                    "mortar_spec": "Type N",
                    "material_sku": "credit valley",
                }
            ],
            query="418 Oakwood Ave",
            yard_stock={"Credit Valley": 4.5},
        )
        assert mat["count"] == 1
        assert mat["matches"][0]["yard_stock_qty"] == 4.5

        # 5. Pre-dispatch 72h readiness
        ready = dispatch_check_readiness(
            principal=FOREMAN,
            upcoming_jobs=[
                {
                    "job_number": "J-1",
                    "service_address": "10 Main St",
                    "hours_until_start": 48,
                    "contract_signed": True,
                    "deposit_received": True,
                    "materials_confirmed": True,
                    "bin_confirmed": True,
                    "subcontractor_assigned": True,
                },
                {
                    "job_number": "J-2",
                    "service_address": "20 Queen St",
                    "hours_until_start": 24,
                    "contract_signed": True,
                    "deposit_received": False,
                    "materials_confirmed": True,
                    "bin_confirmed": False,
                    "subcontractor_assigned": True,
                },
            ],
            within_hours=72,
        )
        assert ready["ready_count"] == 1
        assert ready["blocked_count"] == 1
        assert ready["blocked_jobs"][0]["missing_gates"] == ["deposit_received", "bin_confirmed"]

        # 6. Vendors by trade & GTA area
        v_res = vendors_find_preferred(
            principal=FOREMAN,
            vendors=[
                {"name": "Peel Masonry Supply", "trade": "masonry_supply", "area": "Mississauga", "preferred": True},
                {"name": "York Supply", "trade": "masonry_supply", "area": "Richmond Hill", "preferred": True},
            ],
            trade="masonry",
            area="Mississauga",
        )
        assert v_res["count"] == 1
        assert v_res["vendors"][0]["name"] == "Peel Masonry Supply"

        # 7. Equipment maintenance
        eq = equipment_maintenance_status(
            principal=FOREMAN,
            equipment=[
                {"asset_id": "SAW-1", "name": "Stihl TS420", "next_service_due": "2026-05-10"},
                {"asset_id": "TRK-2", "name": "F-350 Dump", "next_service_due": "2026-05-22"},
                {"asset_id": "SCF-3", "name": "Scaffold Set", "next_service_due": "2026-08-01"},
            ],
            due_within_days=14,
            today="2026-05-15",
        )
        assert eq["overdue_count"] == 1
        assert eq["due_soon_count"] == 1

        # 8 & 9. Store-backed per-address dossier + warranty deficiency
        generate_quote_document(
            ctx,
            principal=OFFICE,
            owner_name="Sarah Patel",
            service_address="418 Oakwood Ave.",
            phone="+14165550182",
            email="sarah@example.com",
            scope_of_work="Chimney repointing",
        )
        w_res = warranty_list_and_log_deficiency(
            ctx,
            principal=OFFICE,
            job_number="J-418",
            service_address="418 Oakwood Ave",
            description="Hairline crack in crown cap",
            deficiency_cost=350.0,
        )
        assert w_res["ok"] is True
        assert w_res["created_draft_id"].startswith("drf_")
        assert w_res["total_deficiency_cost"] == 350.0

        dossier = address_get_dossier(ctx, principal=OFFICE, service_address="418 oakwood ave")
        assert dossier["ok"] is True
        assert dossier["record_count"] == 2
        types = {r["draft_type"] for r in dossier["records"]}
        assert types == {"quote_document", "deficiency_record"}

        # 10. Holdbacks
        hb = holdbacks_list_status(
            principal=OFFICE,
            holdbacks=[
                {"job_number": "J-10", "customer_name": "Condo A", "amount": 4500.0, "release_date": "2026-05-10"},
                {"job_number": "J-11", "customer_name": "Condo B", "amount": 3000.0, "release_date": "2026-06-15"},
                {"job_number": "J-12", "customer_name": "Old", "amount": 1000.0, "status": "released"},
            ],
            today="2026-05-15",
        )
        assert hb["active_count"] == 2
        assert hb["total_held"] == 7500.0
        assert hb["releasable_now_count"] == 1

        # 11. Net HST (owner/admin only)
        assert tax_estimate_net_hst(
            principal=OFFICE,
            hst_collected=13000.0,
            input_tax_credits=4200.0,
        ) == {"ok": False, "error": "forbidden"}

        hst = tax_estimate_net_hst(
            principal=OWNER,
            hst_collected=13000.0,
            input_tax_credits=4200.0,
        )
        assert hst["ok"] is True
        assert hst["net_hst_owing"] == 8800.0
        assert hst["refund_expected"] is False
    finally:
        store.close()
