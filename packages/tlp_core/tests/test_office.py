from datetime import UTC, date, datetime, timedelta

import pytest
from tlp_core.models import JobRecordModel
from tlp_core.office import Line, Office, Receivable
from tlp_core.surreal_store import SurrealStore

PHONE = "+14165550111"


@pytest.fixture
def store():
    db = SurrealStore()
    db.upsert_job(JobRecordModel(job_number="A", customer_id="c1"))
    db.upsert_worker(PHONE, "Test", role="office")
    yield db
    db.close()


def test_estimate_to_invoice(store):
    ops = Office(store, PHONE)
    photo = store.create_draft(
        "annotated_photo",
        {"job_reference": "A", "original_ref": "site", "annotated_ref": "img://2"},
        PHONE,
    )["draft_id"]
    lines = [Line(description="<brick>", quantity=3, unit_cents=199)]
    with pytest.raises(ValueError):
        ops.estimate("A", ["missing"], lines)
    store.upsert_job(JobRecordModel(job_number="B"))
    with pytest.raises(ValueError):
        ops.estimate("B", [photo], lines)
    result = ops.estimate("A", [photo], lines)
    doc = store.get_draft(result["draft_id"])["payload"]["document_html"]
    assert "&lt;brick&gt;" in doc and "$5.97" in doc and "img://2" in doc
    today = date(2026, 12, 31)
    with pytest.raises(ValueError):
        ops.invoice(result["draft_id"], today, today)
    store.transition_draft(
        result["draft_id"],
        expected_content_hash=result["content_hash"],
        actor=PHONE,
        new_state="approved",
    )
    assert ops.daily_billing(today)["ready"] == [result["draft_id"]]
    invoice = ops.invoice(result["draft_id"], today, today)
    assert ops.invoice(result["draft_id"], today, today) == invoice
    with pytest.raises(ValueError):
        ops.invoice(result["draft_id"], today, today + timedelta(days=1))
    assert ops.daily_billing(today) == {
        "ready": [],
        "pending": [invoice["draft_id"]],
        "receivables": None,
    }


def test_roles_and_ar(store):
    today = date(2026, 12, 31)
    balances = [
        Receivable(
            invoice_id=str(i),
            job_number="A",
            due=today + timedelta(days=i - 1),
            total_cents=500,
            balance_cents=b,
        )
        for i, b in enumerate([200, 0, 500])
    ]
    store.upsert_worker(PHONE, "Test", role="billing")
    ops = Office(store, PHONE, balances)
    report = ops.daily_billing(today)
    assert report["overdue_cents"] == 200 and report["outstanding_cents"] == 700
    assert [r["status"] for r in report["receivables"]] == ["overdue", "paid", "current"]
    with pytest.raises(PermissionError):
        ops.estimate("A", [], [])
    store.deactivate_worker(PHONE)
    with pytest.raises(PermissionError):
        ops.daily_billing(today)


def test_shift_overlap(store):
    ops = Office(store, PHONE)
    start = datetime(2027, 1, 1, 9, tzinfo=UTC)
    hour = timedelta(hours=1)
    ops.shift("A", PHONE, start, start + hour)
    ops.shift("A", PHONE, start + hour, start + 2 * hour)
    assert len(ops.schedule(start.date())) == 2
    with pytest.raises(ValueError, match="Overlapping"):
        ops.shift("A", PHONE, start + hour / 2, start + hour)
