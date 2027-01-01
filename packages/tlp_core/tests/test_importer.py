from __future__ import annotations

import os
from pathlib import Path

import pytest

from tlp_core.importer import import_lead_tracker_csv, parse_money, scan_address_archive
from tlp_core.surreal_store import SurrealStore

SAMPLE_21_COL_CSV = """\ufeffCustomer Name,Lead Received Date,Lead Route,Lead Source,Street Address,City,Estimator,Lead Status,F/U 1,F/U 2,Team,Total Contract $,Sub $,Materials $,Net Contract $,Profit Margin $,Job Number,Phone,Email,Work Type,Notes
Jane Smith,2026-03-10,Phone,Google,123 Maple Ave.,Toronto,Chris,Booked,2026-03-12,2026-03-15,Crew A,"$12,345.67","$1,200.00","$2,450.50","$10,925.37","$7,274.87",2026-101,416-555-0101,jane@example.com,chimney_repoint,Front chimney
Bob Miller,2026-03-11,Web Form,Referral,45 King St W,Mississauga,David,Quoted,2026-03-14,,Crew B,"$5,000.00","$0.00","$800.00","","$4,200.00",2026-102,905-555-0199,bob@example.com,parging,South wall
Alice Brown,2026-03-12,Email,Repeat,88 Queen St,Oakville,Chris,New,2026-03-16,,,,"(500)","$300.00","$2,000.00","$1,700.00",,647-555-0188,alice@example.com,,Lead without job number
,,,,,,,,,,,,,,,,,,,,
TOTAL,,,,,,,,,,,"$17,345.67","$1,200.00","$3,550.50","$12,925.37","$13,174.87",,,,,
"""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$12,345.67", 12345.67),
        ("  $1,200.50  ", 1200.50),
        ("(500)", -500.0),
        ("($1,250.25)", -1250.25),
        ("$(500)", -500.0),
        ("-$425.75", -425.75),
        ("$-425.75", -425.75),
        ("0", 0.0),
        ("-0", 0.0),
        ("", 0.0),
        ("   ", 0.0),
        ("N/A", 0.0),
        ("invalid", 0.0),
        ("(-500)", 0.0),
        ("NaN", 0.0),
        ("inf", 0.0),
        ("-inf", 0.0),
        (None, 0.0),
        (250, 250.0),
        (19.99, 19.99),
    ],
)
def test_parse_money(raw: object, expected: float) -> None:
    assert parse_money(raw) == expected  # type: ignore[arg-type]


def test_import_lead_tracker_csv_upserts_and_is_idempotent() -> None:
    store = SurrealStore("mem://")
    try:
        result1 = import_lead_tracker_csv(SAMPLE_21_COL_CSV, store=store)

        assert result1["imported_count"] == 3
        assert result1["skipped_count"] == 2  # blank row + TOTAL summary row
        assert result1["total_contract_value"] == pytest.approx(17925.37)
        assert len(result1["jobs"]) == 3

        # Verify first job with explicit Net Contract $ and 6-category JobCardBudget
        job1 = store.get_job("2026-101")
        assert job1 is not None
        assert job1.customer_id == "Jane Smith"
        assert job1.customer_phone_e164 == "+14165550101"
        assert job1.work_type == "chimney_repoint"
        assert job1.contract_amount_net == pytest.approx(10925.37)
        assert job1.budgets.materials == pytest.approx(2450.50)
        assert job1.budgets.subcontractors == pytest.approx(1200.0)
        assert job1.budgets.employee_labour == 0.0
        assert job1.budgets.equipment_rentals == 0.0
        assert job1.budgets.disposal_trucking == 0.0
        assert job1.budgets.other_job_expenses == 0.0
        assert job1.status == "booked"
        # Customer-safe next_step must not leak costs/margins
        assert "1200" not in job1.next_step
        assert "2450" not in job1.next_step
        assert "7274" not in job1.next_step
        assert "123 Maple Ave., Toronto" in job1.next_step

        # Verify fallback to Total Contract $ when Net Contract $ is blank
        job2 = store.get_job("2026-102")
        assert job2 is not None
        assert job2.contract_amount_net == pytest.approx(5000.0)
        assert job2.budgets.materials == pytest.approx(800.0)
        assert job2.budgets.subcontractors == 0.0

        # Verify negative Sub $ "(500)" is safely clamped to 0.0 in JobCardBudget
        # and synthetic LEAD-* job number is deterministic
        lead_job_summary = result1["jobs"][2]
        assert lead_job_summary["job_number"].startswith("LEAD-")
        lead_job = store.get_job(lead_job_summary["job_number"])
        assert lead_job is not None
        assert lead_job.budgets.subcontractors == 0.0
        assert lead_job.budgets.materials == pytest.approx(300.0)
        assert lead_job.contract_amount_net == pytest.approx(2000.0)

        # Re-importing the exact same CSV is idempotent (no duplicate jobs in SurrealStore)
        result2 = import_lead_tracker_csv(SAMPLE_21_COL_CSV, store=store)
        assert result2["imported_count"] == 3
        assert result2["skipped_count"] == 2
        assert result2["jobs"][2]["job_number"] == lead_job_summary["job_number"]
        assert len(store.list_jobs()) == 3
    finally:
        store.close()


def test_import_lead_tracker_csv_empty_input() -> None:
    store = SurrealStore("mem://")
    try:
        res = import_lead_tracker_csv("", store=store)
        assert res == {
            "imported_count": 0,
            "skipped_count": 0,
            "total_contract_value": 0.0,
            "jobs": [],
        }
        assert store.list_jobs() == []
    finally:
        store.close()


def test_scan_address_archive_categorizes_and_enforces_containment(tmp_path: Path) -> None:
    archive_root = tmp_path / "icloud_export"
    archive_root.mkdir()

    # Valid address folders
    addr1 = archive_root / "123 Maple Ave., Toronto"
    (addr1 / "Before Photos").mkdir(parents=True)
    (addr1 / "Before Photos" / "chimney_01.JPG").write_bytes(b"jpg-bytes")
    (addr1 / "after.heic").write_bytes(b"heic-bytes")
    (addr1 / "Quote_123_Maple.pdf").write_bytes(b"%PDF-1.4")
    (addr1 / "notes.docx").write_bytes(b"docx-bytes")
    (addr1 / ".DS_Store").write_bytes(b"hidden")
    (addr1 / "._chimney_01.JPG").write_bytes(b"appledouble")

    addr2 = archive_root / "45 King St W"
    addr2.mkdir()
    (addr2 / "contract.PDF").write_bytes(b"%PDF-1.4")
    (addr2 / "site.png").write_bytes(b"png-bytes")
    (addr2 / "ignored.tmp").write_bytes(b"tmp")

    # Hidden / macOS metadata directories and top-level stray file should be skipped
    (archive_root / ".hidden_dir").mkdir()
    (archive_root / "__MACOSX").mkdir()
    (archive_root / "readme.txt").write_text("stray file", encoding="utf-8")

    # External secret outside root_dir to test symlink escape containment
    outside_dir = tmp_path / "outside_secrets"
    outside_dir.mkdir()
    outside_secret = outside_dir / "secret.pdf"
    outside_secret.write_bytes(b"secret")
    outside_photo = outside_dir / "private.jpg"
    outside_photo.write_bytes(b"private")

    os.symlink(outside_dir, archive_root / "999 Escape Blvd")
    os.symlink(outside_secret, addr1 / "escaped_doc.pdf")
    os.symlink(outside_photo, addr1 / "escaped_photo.jpg")

    # Symlink loop inside addr2 must not hang
    os.symlink(addr2, addr2 / "self_loop")

    scanned = scan_address_archive(archive_root)
    assert len(scanned) == 2

    by_key = {item["address_key"]: item for item in scanned}
    assert set(by_key.keys()) == {"123 maple ave toronto", "45 king st w"}

    entry1 = by_key["123 maple ave toronto"]
    assert entry1["street_address"] == "123 Maple Ave., Toronto"
    assert entry1["photo_files"] == [
        "123 Maple Ave., Toronto/after.heic",
        "123 Maple Ave., Toronto/Before Photos/chimney_01.JPG",
    ]
    assert entry1["document_files"] == [
        "123 Maple Ave., Toronto/notes.docx",
        "123 Maple Ave., Toronto/Quote_123_Maple.pdf",
    ]

    entry2 = by_key["45 king st w"]
    assert entry2["street_address"] == "45 King St W"
    assert entry2["photo_files"] == ["45 King St W/site.png"]
    assert entry2["document_files"] == ["45 King St W/contract.PDF"]


def test_scan_address_archive_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_address_archive(tmp_path / "does_not_exist")
