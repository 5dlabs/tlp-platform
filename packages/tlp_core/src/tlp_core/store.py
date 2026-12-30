"""Minimal SQLite operational store for Three Little Pigs Masonry.

Invariants:
- Zero second financial ledger: no invoice, bill, payment, approve, or post methods.
- Idempotent intake_events keyed on (source, external_id) for MessageSid / call_id deduplication.
- Drafts carry a deterministic SHA-256 content_hash (anti-TOCTOU) and stay in pending_office_review.
- Append-only audit_log capturing every tool call and security/intake decision.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Literal

from tlp_core.models import AuditEvent, DraftRecord, IntakeEvent, WorkerRecord, utc_now_iso
from tlp_core.security import normalize_phone_e164


def compute_content_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Store:
    """SQLite operational store (dev/test) with Postgres-ready schema conventions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    phone_e164 TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'crew',
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS intake_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    caller_phone TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(source, external_id)
                );

                CREATE TABLE IF NOT EXISTS drafts (
                    draft_id TEXT PRIMARY KEY,
                    draft_type TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'pending_office_review',
                    content_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_by_phone TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def upsert_worker(
        self,
        phone: str,
        name: str,
        role: str = "crew",
        active: bool = True,
    ) -> WorkerRecord:
        phone_e164 = normalize_phone_e164(phone)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO workers (phone_e164, name, role, active)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(phone_e164) DO UPDATE SET
                    name = excluded.name,
                    role = excluded.role,
                    active = excluded.active
                """,
                (phone_e164, name, role, 1 if active else 0),
            )
        return WorkerRecord(phone_e164=phone_e164, name=name, role=role, active=active)

    def get_active_worker(self, phone: str) -> WorkerRecord | None:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return None
        row = self._conn.execute(
            "SELECT phone_e164, name, role, active FROM workers WHERE phone_e164 = ? AND active = 1",
            (phone_e164,),
        ).fetchone()
        if row is None:
            return None
        return WorkerRecord(
            phone_e164=row["phone_e164"],
            name=row["name"],
            role=row["role"],
            active=bool(row["active"]),
        )

    def record_intake_event(self, event: IntakeEvent) -> tuple[int, bool]:
        """Insert an intake event idempotently. Returns (row_id, is_duplicate)."""
        payload_json = json.dumps(event.payload, sort_keys=True, separators=(",", ":"))
        caller = normalize_phone_e164(event.caller_phone) if event.caller_phone else ""
        try:
            with self._conn:
                cursor = self._conn.execute(
                    """
                    INSERT INTO intake_events (source, external_id, caller_phone, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (event.source, event.external_id, caller, payload_json, event.created_at),
                )
                return int(cursor.lastrowid), False
        except sqlite3.IntegrityError:
            row = self._conn.execute(
                "SELECT id FROM intake_events WHERE source = ? AND external_id = ?",
                (event.source, event.external_id),
            ).fetchone()
            return (int(row["id"]) if row is not None else -1), True

    def create_draft(
        self,
        draft_type: Literal["quote_request", "crew_update", "office_transfer"],
        payload: dict[str, Any],
        created_by_phone: str,
    ) -> DraftRecord:
        draft_id = f"drf_{uuid.uuid4().hex[:12]}"
        content_hash = compute_content_hash(payload)
        created_at = utc_now_iso()
        normalized_phone = normalize_phone_e164(created_by_phone)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO drafts (
                    draft_id, draft_type, state, content_hash, payload_json, created_by_phone, created_at
                ) VALUES (?, ?, 'pending_office_review', ?, ?, ?, ?)
                """,
                (draft_id, draft_type, content_hash, payload_json, normalized_phone, created_at),
            )
        return DraftRecord(
            draft_id=draft_id,
            draft_type=draft_type,
            state="pending_office_review",
            content_hash=content_hash,
            payload=payload,
            created_by_phone=normalized_phone,
            created_at=created_at,
        )

    def get_draft(self, draft_id: str) -> DraftRecord | None:
        row = self._conn.execute(
            """
            SELECT draft_id, draft_type, state, content_hash, payload_json, created_by_phone, created_at
            FROM drafts WHERE draft_id = ?
            """,
            (draft_id,),
        ).fetchone()
        if row is None:
            return None
        return DraftRecord(
            draft_id=row["draft_id"],
            draft_type=row["draft_type"],
            state=row["state"],
            content_hash=row["content_hash"],
            payload=json.loads(row["payload_json"]),
            created_by_phone=row["created_by_phone"],
            created_at=row["created_at"],
        )

    def append_audit(
        self,
        actor: str,
        action: str,
        target_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        created_at = utc_now_iso()
        safe_details = details or {}
        details_json = json.dumps(safe_details, sort_keys=True, separators=(",", ":"))
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO audit_log (actor, action, target_id, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (actor, action, target_id, details_json, created_at),
            )
            row_id = int(cursor.lastrowid)
        return AuditEvent(
            id=row_id,
            actor=actor,
            action=action,
            target_id=target_id,
            details=safe_details,
            created_at=created_at,
        )

    def list_audit_events(self, limit: int = 100) -> list[AuditEvent]:
        rows = self._conn.execute(
            "SELECT id, actor, action, target_id, details_json, created_at FROM audit_log ORDER BY id ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            AuditEvent(
                id=int(row["id"]),
                actor=row["actor"],
                action=row["action"],
                target_id=row["target_id"],
                details=json.loads(row["details_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]
