"""Trusted office tools. All writes are proposals, all prices are CAD cents."""

import re
from datetime import UTC, date, datetime, timedelta
from html import escape
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from tlp_core.models import ExtendedDraftType
from tlp_core.store import compute_content_hash
from tlp_core.surreal_store import SurrealStore


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    description: str = Field(min_length=1, max_length=300)
    quantity: int = Field(strict=True, ge=1, le=100000)
    unit_cents: int = Field(strict=True, gt=0, le=100000000)


class Receivable(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)
    invoice_id: str = Field(min_length=1)
    job_number: str = Field(min_length=1)
    due: date
    total_cents: int = Field(strict=True, gt=0)
    balance_cents: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def valid_balance(self):
        if self.balance_cents > self.total_cents:
            raise ValueError("Balance exceeds total")
        return self


def money(cents: int) -> str:
    return f"${cents // 100:,}.{cents % 100:02}"


def estimate_document(data: dict) -> str:
    """Render a printable, self-contained review document without loading remote media."""
    rows = "".join(
        f"<tr><td>{escape(item['description'])}</td><td>{item['quantity']}</td>"
        f"<td>{money(item['unit_cents'])}</td><td>{money(item['quantity'] * item['unit_cents'])}</td></tr>"
        for item in data["lines"]
    )
    photos = "".join(
        f"<li>{escape(p['draft_id'])} · {escape(p['original_ref'])} → {escape(p['annotated_ref'])}</li>"
        for p in data["photos"]
    )
    return (
        '<!doctype html><meta charset="utf-8"><title>Estimate for review</title>'
        "<style>body{font:16px system-ui;margin:3em}td,th{padding:.6em;text-align:left}</style>"
        f"<h1>Three Little Pigs Masonry</h1><h2>Draft estimate · {escape(data['job_number'])}</h2>"
        f"<table><tr><th>Scope</th><th>Qty</th><th>Unit</th><th>Amount</th></tr>{rows}</table>"
        f"<p>CAD before tax · {money(data['net_cents'])}</p><h3>Site photo references</h3>"
        f"<ul>{photos}</ul><p>Pending office review. Verify dimensions and pricing on site.</p>"
    )


class Office:
    def __init__(self, store: SurrealStore, actor_phone: str, balances: list[Receivable] | None = None):
        self.store = store
        self.actor = actor_phone
        self.balances = None if balances is None else tuple(balances)

    def authorize(self, *roles: str) -> None:
        worker = self.store.get_active_worker(self.actor)
        if (
            not worker
            or self.store.is_blocked(self.actor)
            or worker.role.lower() not in {"office", "admin", *roles}
        ):
            self.store.append_audit(actor=self.actor, action="office.denied", target_id=None, details={})
            raise PermissionError("Active authorized staff only")

    def _save(self, kind: ExtendedDraftType, data: dict, key: str = "") -> dict:
        row = self.store.create_draft(
            kind,
            data,
            self.actor,
            audit_actor=self.actor,
            audit_action=f"tool.propose_{kind}",
            dedup_key=f"{kind}:{key or compute_content_hash(data)}",
            reject_changes=True,
        )
        return {k: row[k] for k in ("draft_id", "state", "content_hash")}

    def _job(self, number: str):
        job = self.store.get_job(number)
        if not job:
            raise ValueError("Unknown job")
        return job

    def estimate(self, job_number: str, photo_ids: list[str], lines: list[Line]) -> dict:
        self.authorize("estimator")
        job = self._job(job_number)
        if not 1 <= len(photo_ids) <= 20 or not 1 <= len(lines) <= 100:
            raise ValueError("Require 1–20 photos and 1–100 priced lines")
        photos = []
        for ident in dict.fromkeys(photo_ids):
            photo = self.store.get_draft(ident)
            if (
                not photo
                or photo["draft_type"] != "annotated_photo"
                or photo["state"] not in {"pending_office_review", "approved"}
                or (photo["payload"].get("job_reference") or "").strip().upper() != job.job_number
            ):
                raise ValueError("Invalid or unrelated photo")
            photos.append(
                {
                    "draft_id": ident,
                    "hash": photo["content_hash"],
                    **{k: photo["payload"][k] for k in ("original_ref", "annotated_ref")},
                }
            )
        items = TypeAdapter(list[Line]).validate_python(lines)
        data = {
            "job_number": job.job_number,
            "photos": photos,
            "lines": [item.model_dump() for item in items],
            "net_cents": sum(item.quantity * item.unit_cents for item in items),
        }
        data["document_html"] = estimate_document(data)
        return self._save("estimate", data)

    def invoice(self, estimate_id: str, issued: date, due: date) -> dict:
        self.authorize("billing")
        source = self.store.get_draft(estimate_id)
        if not source or source["draft_type"] != "estimate" or source["state"] != "approved":
            raise ValueError("Approved estimate required")
        if due < issued:
            raise ValueError("Due date precedes issue date")
        data = source["payload"]
        job = self._job(data["job_number"])
        if not job.customer_id:
            raise ValueError("Missing customer")
        return self._save(
            "invoice",
            {
                "estimate_id": estimate_id,
                "estimate_hash": source["content_hash"],
                "customer_id": job.customer_id,
                "job_number": job.job_number,
                "lines": data["lines"],
                "net_cents": data["net_cents"],
                "issued": issued.isoformat(),
                "due": due.isoformat(),
            },
            estimate_id,
        )

    def daily_billing(self, as_of: date) -> dict:
        self.authorize("billing")
        invoices = self.store.drafts_of_type("invoice")
        used = {r["payload"].get("estimate_id") for r in invoices}
        ready = [
            r["draft_id"]
            for r in self.store.drafts_of_type("estimate")
            if r["state"] == "approved" and r["draft_id"] not in used
        ]
        pending = [r["draft_id"] for r in invoices if r["state"] == "pending_office_review"]
        self.store.append_audit(
            actor=self.actor,
            action="tool.daily_billing",
            target_id=None,
            details={"as_of": as_of.isoformat()},
        )
        if self.balances is None:
            return {"ready": ready, "pending": pending, "receivables": None}
        rows, seen = [], set()
        for item in self.balances:
            if item.invoice_id in seen:
                raise ValueError("Duplicate snapshot invoice")
            seen.add(item.invoice_id)
            days = max(0, (as_of - item.due).days)
            status = "paid" if not item.balance_cents else "overdue" if days else "current"
            rows.append(
                dict(
                    **item.model_dump(mode="json"),
                    status=status,
                    days_overdue=days if item.balance_cents else 0,
                    paid_cents=item.total_cents - item.balance_cents,
                )
            )
        return {
            "ready": ready,
            "pending": pending,
            "receivables": sorted(rows, key=lambda r: r["due"]),
            "outstanding_cents": sum(r["balance_cents"] for r in rows),
            "overdue_cents": sum(r["balance_cents"] for r in rows if r["days_overdue"]),
        }

    def schedule(self, day: date) -> list[dict]:
        """UTC day view, including shifts crossing midnight."""
        self.authorize("dispatcher")
        self.store.append_audit(
            actor=self.actor, action="tool.schedule", target_id=None, details={"day": day.isoformat()}
        )
        start = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        end = start + timedelta(days=1)
        return sorted(
            [
                dict(**row["payload"], state=row["state"], draft_id=row["draft_id"])
                for row in self.store.drafts_of_type("crew_shift")
                if datetime.fromisoformat(row["payload"]["start"]) < end
                and datetime.fromisoformat(row["payload"]["end"]) > start
            ],
            key=lambda row: row["start"],
        )

    def shift(self, job_number: str, worker_phone: str, start: datetime, end: datetime) -> dict:
        self.authorize("dispatcher")
        job = self._job(job_number)
        worker = self.store.get_active_worker(worker_phone)
        if not worker or self.store.is_blocked(worker_phone):
            raise ValueError("Unavailable worker")
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError("Use timezone-aware times")
        a, b = [t.astimezone(UTC).isoformat(timespec="microseconds") for t in (start, end)]
        if b <= a:
            raise ValueError("Invalid shift")
        data = {"worker": worker.phone_e164, "job_number": job.job_number, "start": a, "end": b}
        with self.store._lock:
            for row in self.store.drafts_of_type("crew_shift"):
                other = row["payload"]
                if (
                    other != data
                    and other["worker"] == worker.phone_e164
                    and a < other["end"]
                    and b > other["start"]
                ):
                    raise ValueError("Overlapping assignment")
            return self._save("crew_shift", data)

    def contact(
        self, job_number: str, channel: Literal["callback", "rcs_message"], reason: str, consent_ref: str
    ) -> dict:
        self.authorize("dispatcher", "billing")
        job = self._job(job_number)
        phone = job.customer_phone_e164
        if channel not in {"callback", "rcs_message"} or not consent_ref.strip() or not reason.strip():
            raise ValueError("Channel, purpose and consent reference required")
        if not re.fullmatch(r"\+[1-9][0-9]{7,14}", phone) or self.store.is_blocked(phone):
            raise ValueError("Unavailable destination")
        return self._save(
            channel,
            {
                "job_number": job.job_number,
                "phone": phone,
                "reason": reason.strip(),
                "consent_ref": consent_ref.strip(),
            },
        )
