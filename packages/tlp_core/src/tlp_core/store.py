"""Minimal thread-safe SQLite operational store for Three Little Pigs Masonry.

Invariants:
- Zero second financial ledger: no invoice, bill, payment, approve, or post methods.
- Thread-safe via a reentrant lock guarding all SQLite operations.
- Idempotent intake_events keyed on (source, external_id) for MessageSid / call_id deduplication.
- Drafts carry a deterministic SHA-256 content_hash (anti-TOCTOU), stay in pending_office_review,
  and commit atomically with their audit_log entry in one transaction.
- Database-enforced append-only audit_log via SQLite BEFORE UPDATE / BEFORE DELETE triggers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from tlp_core.models import (
    AuditEvent,
    DraftRecord,
    ExtendedDraftType,
    IntakeEvent,
    WorkerRecord,
    utc_now_iso,
)
from tlp_core.security import normalize_phone_e164

logger = logging.getLogger(__name__)


def compute_content_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Store:
    """Thread-safe SQLite operational store (dev/test) with Postgres-ready schema conventions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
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
                    first_name TEXT NOT NULL DEFAULT '',
                    last_name TEXT NOT NULL DEFAULT '',
                    email TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'crew',
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS blocked_numbers (
                    phone_e164 TEXT PRIMARY KEY,
                    reason TEXT NOT NULL DEFAULT '',
                    blocked_at TEXT NOT NULL,
                    blocked_by TEXT NOT NULL DEFAULT 'system'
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

                CREATE TRIGGER IF NOT EXISTS audit_log_no_update
                BEFORE UPDATE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
                BEFORE DELETE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only');
                END;
                """
            )
            existing_cols = {
                str(row["name"]) for row in self._conn.execute("PRAGMA table_info(workers)").fetchall()
            }
            if "first_name" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE workers ADD COLUMN first_name TEXT NOT NULL DEFAULT ''"
                )
            if "last_name" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE workers ADD COLUMN last_name TEXT NOT NULL DEFAULT ''"
                )
            if "email" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE workers ADD COLUMN email TEXT NOT NULL DEFAULT ''"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_worker(
        self,
        phone: str,
        name: str = "",
        role: str = "crew",
        active: bool = True,
        *,
        first_name: str = "",
        last_name: str = "",
        email: str = "",
    ) -> WorkerRecord:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            raise ValueError("Cannot upsert worker with an empty phone number")
        clean_first = first_name.strip()
        clean_last = last_name.strip()
        display_name = name.strip() or " ".join(p for p in (clean_first, clean_last) if p).strip()
        if not display_name:
            raise ValueError("Worker name or first_name/last_name is required")
        if not clean_first and not clean_last:
            parts = display_name.split(None, 1)
            clean_first = parts[0]
            clean_last = parts[1] if len(parts) > 1 else ""
        clean_email = email.strip()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO workers (phone_e164, name, first_name, last_name, email, role, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(phone_e164) DO UPDATE SET
                        name = excluded.name,
                        first_name = excluded.first_name,
                        last_name = excluded.last_name,
                        email = excluded.email,
                        role = excluded.role,
                        active = excluded.active
                    """,
                    (phone_e164, display_name, clean_first, clean_last, clean_email, role, 1 if active else 0),
                )
        return WorkerRecord(
            phone_e164=phone_e164,
            name=display_name,
            first_name=clean_first,
            last_name=clean_last,
            email=clean_email,
            role=role,
            active=active,
        )

    def remove_worker(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM workers WHERE phone_e164 = ?",
                    (phone_e164,),
                )
                return cursor.rowcount > 0

    def list_workers(self, *, include_inactive: bool = False) -> list[WorkerRecord]:
        with self._lock:
            if include_inactive:
                rows = self._conn.execute(
                    "SELECT phone_e164, name, first_name, last_name, email, role, active FROM workers ORDER BY name ASC, phone_e164 ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT phone_e164, name, first_name, last_name, email, role, active FROM workers WHERE active = 1 ORDER BY name ASC, phone_e164 ASC"
                ).fetchall()
        return [
            WorkerRecord(
                phone_e164=row["phone_e164"],
                name=row["name"],
                first_name=row["first_name"],
                last_name=row["last_name"],
                email=row["email"],
                role=row["role"],
                active=bool(row["active"]),
            )
            for row in rows
        ]

    def deactivate_worker(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "UPDATE workers SET active = 0 WHERE phone_e164 = ?",
                    (phone_e164,),
                )
                return cursor.rowcount > 0

    def get_active_worker(self, phone: str) -> WorkerRecord | None:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT phone_e164, name, first_name, last_name, email, role, active FROM workers WHERE phone_e164 = ? AND active = 1",
                (phone_e164,),
            ).fetchone()
        if row is None:
            return None
        return WorkerRecord(
            phone_e164=row["phone_e164"],
            name=row["name"],
            first_name=row["first_name"],
            last_name=row["last_name"],
            email=row["email"],
            role=row["role"],
            active=bool(row["active"]),
        )

    def block_number(self, phone: str, reason: str = "", blocked_by: str = "system") -> str:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            raise ValueError("Cannot block an empty phone number")
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO blocked_numbers (phone_e164, reason, blocked_at, blocked_by)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(phone_e164) DO UPDATE SET
                        reason = excluded.reason,
                        blocked_at = excluded.blocked_at,
                        blocked_by = excluded.blocked_by
                    """,
                    (phone_e164, reason, now, blocked_by),
                )
        return phone_e164

    def unblock_number(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM blocked_numbers WHERE phone_e164 = ?",
                    (phone_e164,),
                )
                return cursor.rowcount > 0

    def is_blocked(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM blocked_numbers WHERE phone_e164 = ?",
                (phone_e164,),
            ).fetchone()
        return row is not None

    def seed_from_file(self, path: str | Path) -> dict[str, int]:
        """Idempotently seed workers and blocked numbers from a JSON file (skips cleanly if missing)."""
        seed_path = Path(path)
        if not seed_path.exists():
            logger.warning("TLP seed file not found at %s; continuing with empty seed.", seed_path)
            return {"workers": 0, "blocked": 0}
        try:
            data = json.loads(seed_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in seed file {seed_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Seed file {seed_path} must contain a JSON object")
        raw_workers = data.get("workers", [])
        raw_blocked = data.get("blocked", [])
        if not isinstance(raw_workers, list) or not isinstance(raw_blocked, list):
            raise ValueError(f"Seed file {seed_path} 'workers' and 'blocked' must be lists")

        # Validate all entries before mutating so malformed input leaves zero partial seeds.
        validated_workers: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_workers):
            if not isinstance(item, dict) or not normalize_phone_e164(str(item.get("phone", ""))):
                raise ValueError(f"Invalid worker entry at index {idx} in {seed_path}")
            name = str(item.get("name", "")).strip()
            first = str(item.get("first_name", "")).strip()
            last = str(item.get("last_name", "")).strip()
            if not (name or first or last):
                raise ValueError(f"Worker entry at index {idx} in {seed_path} requires a name")
            validated_workers.append(
                {
                    "phone": str(item["phone"]),
                    "name": name,
                    "first_name": first,
                    "last_name": last,
                    "email": str(item.get("email", "")),
                    "role": str(item.get("role", "crew")),
                    "active": bool(item.get("active", True)),
                }
            )
        validated_blocked: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_blocked):
            if not isinstance(item, dict) or not normalize_phone_e164(str(item.get("phone", ""))):
                raise ValueError(f"Invalid blocked entry at index {idx} in {seed_path}")
            validated_blocked.append(
                {
                    "phone": str(item["phone"]),
                    "reason": str(item.get("reason", "")),
                    "blocked_by": str(item.get("blocked_by", "seed")),
                }
            )

        with self._lock:
            for item in validated_workers:
                self.upsert_worker(**item)
            for item in validated_blocked:
                self.block_number(**item)
        return {"workers": len(validated_workers), "blocked": len(validated_blocked)}

    def has_intake_event(self, source: str, external_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM intake_events WHERE source = ? AND external_id = ?",
                (source, external_id),
            ).fetchone()
        return row is not None

    def record_intake_event(self, event: IntakeEvent) -> tuple[int, bool]:
        """Insert an intake event idempotently. Returns (row_id, is_duplicate)."""
        payload_json = json.dumps(event.payload, sort_keys=True, separators=(",", ":"))
        caller = normalize_phone_e164(event.caller_phone) if event.caller_phone else ""
        with self._lock:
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
        draft_type: ExtendedDraftType,
        payload: dict[str, Any],
        created_by_phone: str,
        *,
        audit_actor: str | None = None,
        audit_action: str | None = None,
        audit_details: dict[str, Any] | None = None,
    ) -> DraftRecord:
        """Create a pending_office_review draft, atomically writing its audit_log row when provided."""
        draft_id = f"drf_{uuid.uuid4().hex[:12]}"
        content_hash = compute_content_hash(payload)
        created_at = utc_now_iso()
        normalized_phone = normalize_phone_e164(created_by_phone)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO drafts (
                        draft_id, draft_type, state, content_hash, payload_json, created_by_phone, created_at
                    ) VALUES (?, ?, 'pending_office_review', ?, ?, ?, ?)
                    """,
                    (draft_id, draft_type, content_hash, payload_json, normalized_phone, created_at),
                )
                if audit_action is not None:
                    merged_details = dict(audit_details or {})
                    merged_details.setdefault("state", "pending_office_review")
                    merged_details.setdefault("content_hash", content_hash)
                    details_json = json.dumps(
                        merged_details, sort_keys=True, separators=(",", ":"), default=str
                    )
                    self._conn.execute(
                        """
                        INSERT INTO audit_log (actor, action, target_id, details_json, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (audit_actor or normalized_phone or "system", audit_action, draft_id, details_json, created_at),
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
        with self._lock:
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

    def list_drafts(
        self,
        state: str | None = None,
        draft_type: ExtendedDraftType | None = None,
        limit: int = 100,
    ) -> list[DraftRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT draft_id, draft_type, state, content_hash, payload_json, created_by_phone, created_at
                FROM drafts
                WHERE (? IS NULL OR state = ?)
                  AND (? IS NULL OR draft_type = ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (state, state, draft_type, draft_type, limit),
            ).fetchall()
        return [
            DraftRecord(
                draft_id=row["draft_id"],
                draft_type=row["draft_type"],
                state=row["state"],
                content_hash=row["content_hash"],
                payload=json.loads(row["payload_json"]),
                created_by_phone=row["created_by_phone"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def append_audit(
        self,
        actor: str,
        action: str,
        target_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        created_at = utc_now_iso()
        safe_details = details or {}
        details_json = json.dumps(safe_details, sort_keys=True, separators=(",", ":"), default=str)
        with self._lock:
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
        with self._lock:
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
