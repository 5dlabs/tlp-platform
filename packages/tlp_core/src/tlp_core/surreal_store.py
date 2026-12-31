"""Embedded SurrealDB 3.0 operational store for Three Little Pigs Masonry.

Uses SurrealKV (`surrealkv://` or `surrealkv+versioned://`) for single-writer on-disk persistence,
or `mem://` for ephemeral tests. The same schema and queries work unchanged against a remote
SurrealDB server URL (`ws://` / `wss://`) if scaled beyond one replica later.

Invariants:
- Zero second financial ledger: no direct QuickBooks posting or invoice/bill writes; ``transition_draft``
  is a role-gated state-machine guard used by office review / worker orchestration, never by an LLM tool.
- All 8+ operational tables, full draft state machine with anti-TOCTOU `expected_content_hash`,
  conflict revision tracking on `dedup_key` collisions, single-flight OAuth refresh lock,
  Core/CorePlus quota circuit breakers (75%/85%/95%), agent memory, and vector RAG.
- `audit_log` is append-only and protected by a SurrealQL `DEFINE EVENT` blocking UPDATE/DELETE.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from surrealdb import Surreal

from tlp_core.models import (
    CoaMapping,
    DraftState,
    ExtendedDraftType,
    IntakeEvent,
    JobRecordModel,
    QuotaMode,
    QuotaStatus,
    WorkerRecord,
    utc_now_iso,
)
from tlp_core.security import normalize_phone_e164
from tlp_core.store import compute_content_hash

UNMAPPED_COA_CATEGORY = "Uncategorized / Unmapped QBO Account"
logger = logging.getLogger(__name__)

ALLOWED_INITIAL_DRAFT_STATES = frozenset({"draft", "pending_office_review"})
PRIVILEGED_TRANSITION_ROLES: dict[str, frozenset[str]] = {
    "approved": frozenset({"office", "admin"}),
    "rejected": frozenset({"office", "admin"}),
    "posting": frozenset({"system_worker"}),
    "posted": frozenset({"system_worker"}),
}

ALLOWED_DRAFT_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"pending_office_review", "conflict_flagged", "approved", "rejected", "blocked_closed_period"}),
    "pending_office_review": frozenset({"conflict_flagged", "approved", "rejected", "blocked_closed_period"}),
    "conflict_flagged": frozenset({"pending_office_review", "approved", "rejected", "blocked_closed_period"}),
    "approved": frozenset({"posting", "blocked_closed_period"}),
    "rejected": frozenset(),
    "posting": frozenset({"posted", "failed_retryable", "blocked_closed_period"}),
    "failed_retryable": frozenset({"posting", "blocked_closed_period"}),
    "blocked_closed_period": frozenset({"pending_office_review", "approved", "rejected"}),
    "posted": frozenset(),
}


def _first_rows(result: Any) -> list[dict[str, Any]]:
    """Extract row dicts from SurrealDB 3.0 `query(...).execute()` result."""
    if not isinstance(result, list) or not result:
        return []
    first = result[0]
    if isinstance(first, list):
        return [r for r in first if isinstance(r, dict)]
    return [r for r in result if isinstance(r, dict)]


def _last_rows(result: Any) -> list[dict[str, Any]]:
    if not isinstance(result, list) or not result:
        return []
    last = result[-1]
    if isinstance(last, list):
        return [r for r in last if isinstance(r, dict)]
    return [r for r in result if isinstance(r, dict)]


def _strip_id(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "id"}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class SurrealStore:
    """Thread-safe embedded SurrealDB store covering operational state, memory, and vector RAG."""

    def __init__(
        self,
        url: str = "mem://",
        namespace: str = "tlp",
        database: str = "platform",
    ) -> None:
        self._url = url
        self._namespace = namespace
        self._database = database
        self._lock = threading.RLock()
        if url.startswith("surrealkv://") or url.startswith("surrealkv+versioned://"):
            raw_path = url.split("://", 1)[1]
            if raw_path:
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = Surreal(url)
        with self._lock:
            self._db.use(namespace, database)
            self._init_schema()

    def _init_schema(self) -> None:
        schema = """
        DEFINE TABLE IF NOT EXISTS jobs SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS workers SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS blocked_numbers SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS intake_events SCHEMALESS;
        DEFINE INDEX IF NOT EXISTS idx_intake_unique ON TABLE intake_events FIELDS source, external_id UNIQUE;
        DEFINE TABLE IF NOT EXISTS drafts SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS coa_category_map SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS qbo_oauth_tokens SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS api_quota_usage SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS audit_log SCHEMALESS;
        DEFINE EVENT IF NOT EXISTS audit_log_append_only ON TABLE audit_log
            WHEN $event = "UPDATE" OR $event = "DELETE" THEN {
                THROW "audit_log is append-only";
            };
        DEFINE TABLE IF NOT EXISTS agent_memory SCHEMALESS;
        DEFINE TABLE IF NOT EXISTS knowledge_docs SCHEMALESS;
        """
        self._db.query(schema).execute()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- jobs ---

    def upsert_job(self, job: JobRecordModel) -> JobRecordModel:
        normalized_job = job.model_copy(
            update={
                "job_number": job.job_number.strip().upper(),
                "customer_phone_e164": normalize_phone_e164(job.customer_phone_e164)
                if job.customer_phone_e164
                else "",
            }
        )
        doc = normalized_job.model_dump()
        with self._lock:
            self._db.query(
                'UPSERT type::record("jobs", $k) CONTENT $doc;',
                {"k": normalized_job.job_number, "doc": doc},
            ).execute()
        return normalized_job

    def get_job(self, job_number: str) -> JobRecordModel | None:
        key = job_number.strip().upper()
        with self._lock:
            res = self._db.query(
                'SELECT * FROM type::record("jobs", $k);',
                {"k": key},
            ).execute()
        rows = _first_rows(res)
        if not rows:
            return None
        return JobRecordModel.model_validate(_strip_id(rows[0]))

    def list_jobs(self, limit: int = 100) -> list[JobRecordModel]:
        with self._lock:
            res = self._db.query(
                "SELECT * FROM jobs ORDER BY job_number ASC LIMIT $lim;",
                {"lim": limit},
            ).execute()
        return [JobRecordModel.model_validate(_strip_id(r)) for r in _first_rows(res)]

    # --- workers ---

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
        record = WorkerRecord(
            phone_e164=phone_e164,
            name=display_name,
            first_name=clean_first,
            last_name=clean_last,
            email=email.strip(),
            role=role,
            active=active,
        )
        with self._lock:
            self._db.query(
                'UPSERT type::record("workers", $k) CONTENT $doc;',
                {"k": phone_e164, "doc": record.model_dump()},
            ).execute()
        return record

    def remove_worker(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            res = self._db.query(
                'SELECT phone_e164 FROM type::record("workers", $k);',
                {"k": phone_e164},
            ).execute()
            if not _first_rows(res):
                return False
            self._db.query(
                'DELETE type::record("workers", $k);',
                {"k": phone_e164},
            ).execute()
            return True

    def list_workers(self, *, include_inactive: bool = False) -> list[WorkerRecord]:
        query = (
            "SELECT * FROM workers ORDER BY name ASC, phone_e164 ASC;"
            if include_inactive
            else "SELECT * FROM workers WHERE active = true ORDER BY name ASC, phone_e164 ASC;"
        )
        with self._lock:
            res = self._db.query(query).execute()
        return [WorkerRecord.model_validate(_strip_id(r)) for r in _first_rows(res)]

    def deactivate_worker(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            existing = self.get_active_worker(phone_e164)
            if existing is None:
                return False
            self._db.query(
                'UPDATE type::record("workers", $k) SET active = false;',
                {"k": phone_e164},
            ).execute()
            return True

    def get_active_worker(self, phone: str) -> WorkerRecord | None:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return None
        with self._lock:
            res = self._db.query(
                'SELECT * FROM type::record("workers", $k) WHERE active = true;',
                {"k": phone_e164},
            ).execute()
        rows = _first_rows(res)
        if not rows:
            return None
        return WorkerRecord.model_validate(_strip_id(rows[0]))

    # --- blocked_numbers ---

    def block_number(self, phone: str, reason: str = "", blocked_by: str = "system") -> str:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            raise ValueError("Cannot block an empty phone number")
        doc = {
            "phone_e164": phone_e164,
            "reason": reason,
            "blocked_at": utc_now_iso(),
            "blocked_by": blocked_by,
        }
        with self._lock:
            self._db.query(
                'UPSERT type::record("blocked_numbers", $k) CONTENT $doc;',
                {"k": phone_e164, "doc": doc},
            ).execute()
        return phone_e164

    def unblock_number(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            if not self.is_blocked(phone_e164):
                return False
            self._db.query(
                'DELETE type::record("blocked_numbers", $k);',
                {"k": phone_e164},
            ).execute()
            return True

    def is_blocked(self, phone: str) -> bool:
        phone_e164 = normalize_phone_e164(phone)
        if not phone_e164:
            return False
        with self._lock:
            res = self._db.query(
                'SELECT phone_e164 FROM type::record("blocked_numbers", $k);',
                {"k": phone_e164},
            ).execute()
        return bool(_first_rows(res))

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

    # --- intake_events ---

    def has_intake_event(self, source: str, external_id: str) -> bool:
        with self._lock:
            res = self._db.query(
                "SELECT external_id FROM intake_events WHERE source = $s AND external_id = $e LIMIT 1;",
                {"s": source, "e": external_id},
            ).execute()
        return bool(_first_rows(res))

    def record_intake_event(self, event: IntakeEvent) -> tuple[str, bool]:
        caller = normalize_phone_e164(event.caller_phone) if event.caller_phone else ""
        key = f"{event.source}:{event.external_id}"
        doc = {
            "event_key": key,
            "source": event.source,
            "external_id": event.external_id,
            "caller_phone": caller,
            "payload": event.payload,
            "created_at": event.created_at,
        }
        with self._lock:
            if self.has_intake_event(event.source, event.external_id):
                return key, True
            try:
                self._db.query(
                    'CREATE type::record("intake_events", $k) CONTENT $doc;',
                    {"k": key, "doc": doc},
                ).execute()
                return key, False
            except Exception:
                if self.has_intake_event(event.source, event.external_id):
                    return key, True
                raise

    # --- drafts (full lifecycle + anti-TOCTOU + conflict revisions) ---

    def create_draft(
        self,
        draft_type: ExtendedDraftType,
        payload: dict[str, Any],
        created_by_phone: str,
        *,
        dedup_key: str | None = None,
        initial_state: DraftState = "pending_office_review",
        audit_actor: str | None = None,
        audit_action: str | None = None,
        audit_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if initial_state not in ALLOWED_INITIAL_DRAFT_STATES:
            raise ValueError(
                f"Invalid initial_state={initial_state!r}; allowed: {sorted(ALLOWED_INITIAL_DRAFT_STATES)}"
            )
        content_hash = compute_content_hash(payload)
        now = utc_now_iso()
        normalized_phone = normalize_phone_e164(created_by_phone)
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        safe_actor = audit_actor or normalized_phone or "system"
        safe_action = audit_action or f"draft.created.{draft_type}"

        with self._lock:
            existing: dict[str, Any] | None = None
            if dedup_key:
                existing_res = self._db.query(
                    "SELECT * FROM drafts WHERE dedup_key = $dk ORDER BY updated_at DESC, created_at DESC, draft_id DESC LIMIT 1;",
                    {"dk": dedup_key},
                ).execute()
                existing_rows = _first_rows(existing_res)
                if existing_rows:
                    existing = _strip_id(existing_rows[0])

            if existing is not None and existing.get("state") in {
                "approved",
                "posting",
                "posted",
                "failed_retryable",
                "blocked_closed_period",
                "rejected",
            }:
                # Never overwrite protected/terminal drafts; log incoming payload as a separate conflict record.
                draft_id = f"drf_{uuid.uuid4().hex[:12]}"
                state: DraftState = "conflict_flagged"
                doc: dict[str, Any] = {
                    "draft_id": draft_id,
                    "draft_type": draft_type,
                    "state": state,
                    "dedup_key": dedup_key,
                    "content_hash": content_hash,
                    "payload": payload,
                    "revisions": [
                        {
                            "prior_draft_id": existing["draft_id"],
                            "prior_state": existing["state"],
                            "payload": existing["payload"],
                            "content_hash": existing["content_hash"],
                            "recorded_at": existing.get("updated_at") or existing["created_at"],
                        }
                    ],
                    "created_by_phone": normalized_phone,
                    "created_at": now,
                    "updated_at": now,
                }
                write_stmt = 'CREATE type::record("drafts", $k) CONTENT $doc;'
            elif existing is not None:
                draft_id = str(existing["draft_id"])
                revisions = list(existing.get("revisions") or [])
                revisions.append(
                    {
                        "payload": existing["payload"],
                        "content_hash": existing["content_hash"],
                        "recorded_at": existing.get("updated_at") or existing["created_at"],
                    }
                )
                state = "conflict_flagged"
                doc = {
                    **existing,
                    "state": state,
                    "content_hash": content_hash,
                    "payload": payload,
                    "revisions": revisions,
                    "updated_at": now,
                }
                write_stmt = 'UPSERT type::record("drafts", $k) CONTENT $doc;'
            else:
                draft_id = f"drf_{uuid.uuid4().hex[:12]}"
                state = initial_state
                doc = {
                    "draft_id": draft_id,
                    "draft_type": draft_type,
                    "state": state,
                    "dedup_key": dedup_key,
                    "content_hash": content_hash,
                    "payload": payload,
                    "revisions": [],
                    "created_by_phone": normalized_phone,
                    "created_at": now,
                    "updated_at": now,
                }
                write_stmt = 'CREATE type::record("drafts", $k) CONTENT $doc;'

            merged_details = dict(audit_details or {})
            merged_details.update(
                {
                    "state": state,
                    "content_hash": content_hash,
                    "dedup_key": dedup_key,
                    "conflict": state == "conflict_flagged",
                }
            )
            audit_doc = {
                "audit_id": audit_id,
                "actor": safe_actor,
                "action": safe_action,
                "target_id": draft_id,
                "details": json.loads(json.dumps(merged_details, default=str)),
                "created_at": now,
            }
            self._db.query(
                f"BEGIN TRANSACTION; {write_stmt} CREATE type::record(\"audit_log\", $ak) CONTENT $adoc; COMMIT TRANSACTION;",
                {"k": draft_id, "doc": doc, "ak": audit_id, "adoc": audit_doc},
            ).execute()
        return doc

    def get_draft(self, draft_id: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._db.query(
                'SELECT * FROM type::record("drafts", $k);',
                {"k": draft_id},
            ).execute()
        rows = _first_rows(res)
        if not rows:
            return None
        return _strip_id(rows[0])

    def list_drafts(
        self,
        state: DraftState | None = None,
        draft_type: ExtendedDraftType | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: dict[str, Any] = {"lim": limit}
        if state is not None:
            clauses.append("state = $st")
            params["st"] = state
        if draft_type is not None:
            clauses.append("draft_type = $dt")
            params["dt"] = draft_type
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        with self._lock:
            res = self._db.query(
                f"SELECT * FROM drafts {where}ORDER BY created_at ASC LIMIT $lim;",
                params,
            ).execute()
        return [_strip_id(r) for r in _first_rows(res)]

    def transition_draft(
        self,
        draft_id: str,
        *,
        expected_content_hash: str,
        new_state: DraftState,
        actor: str,
        actor_role: str = "unprivileged",
        reason: str = "",
    ) -> dict[str, Any]:
        """Advance a draft's state atomically while enforcing role auth, anti-TOCTOU hash match, and legal transitions."""
        normalized_role = actor_role.strip().lower()
        required_roles = PRIVILEGED_TRANSITION_ROLES.get(new_state)
        if required_roles is not None and normalized_role not in required_roles:
            raise PermissionError(
                f"Role {actor_role!r} is not authorized to transition draft to {new_state!r}"
            )
        with self._lock:
            current = self.get_draft(draft_id)
            if current is None:
                raise KeyError(f"Draft not found: {draft_id}")
            if current["content_hash"] != expected_content_hash:
                self.append_audit(
                    actor=actor,
                    action="draft.transition.toctou_rejected",
                    target_id=draft_id,
                    details={"expected": expected_content_hash, "actual": current["content_hash"]},
                )
                raise ValueError("draft_content_hash mismatch (TOCTOU protection)")
            cur_state = current["state"]
            if new_state not in ALLOWED_DRAFT_TRANSITIONS.get(cur_state, frozenset()):
                raise ValueError(f"Illegal draft state transition: {cur_state} -> {new_state}")
            updated_at = utc_now_iso()
            audit_id = f"aud_{uuid.uuid4().hex[:12]}"
            audit_doc = {
                "audit_id": audit_id,
                "actor": actor,
                "action": "draft.transition",
                "target_id": draft_id,
                "details": {
                    "from": cur_state,
                    "to": new_state,
                    "actor_role": normalized_role,
                    "content_hash": expected_content_hash,
                    "reason": reason,
                },
                "created_at": updated_at,
            }
            self._db.query(
                'BEGIN TRANSACTION; UPDATE type::record("drafts", $k) SET state = $st, updated_at = $ts; '
                'CREATE type::record("audit_log", $ak) CONTENT $adoc; COMMIT TRANSACTION;',
                {"k": draft_id, "st": new_state, "ts": updated_at, "ak": audit_id, "adoc": audit_doc},
            ).execute()
            current["state"] = new_state
            current["updated_at"] = updated_at
            return current

    # --- coa_category_map ---

    def map_coa_account(self, qbo_account_id: str, category: str) -> CoaMapping:
        mapping = CoaMapping(qbo_account_id=qbo_account_id.strip(), category=category.strip())
        with self._lock:
            self._db.query(
                'UPSERT type::record("coa_category_map", $k) CONTENT $doc;',
                {"k": mapping.qbo_account_id, "doc": mapping.model_dump()},
            ).execute()
        return mapping

    def resolve_coa_category(self, qbo_account_id: str) -> str:
        key = qbo_account_id.strip()
        with self._lock:
            res = self._db.query(
                'SELECT category FROM type::record("coa_category_map", $k);',
                {"k": key},
            ).execute()
        rows = _first_rows(res)
        if not rows:
            return UNMAPPED_COA_CATEGORY
        return str(rows[0].get("category") or UNMAPPED_COA_CATEGORY)

    # --- qbo_oauth_tokens (metadata + single-flight advisory refresh lock) ---

    def save_oauth_tokens_meta(
        self,
        provider: str,
        *,
        expires_at: int,
        last_refresh_at: int,
        token_ref: str,
    ) -> None:
        doc = {
            "provider": provider,
            "expires_at": int(expires_at),
            "last_refresh_at": int(last_refresh_at),
            "token_ref": token_ref,
        }
        with self._lock:
            self._db.query(
                'UPSERT type::record("qbo_oauth_tokens", $k) MERGE $doc;',
                {"k": provider, "doc": doc},
            ).execute()

    def acquire_refresh_lock(
        self,
        provider: str,
        owner: str,
        ttl_seconds: int = 30,
        now: float | None = None,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            res = self._db.query(
                'SELECT lock_owner, lock_expires_at FROM type::record("qbo_oauth_tokens", $k);',
                {"k": provider},
            ).execute()
            rows = _first_rows(res)
            if rows:
                cur_owner = rows[0].get("lock_owner")
                cur_exp = float(rows[0].get("lock_expires_at") or 0.0)
                if cur_owner and cur_owner != owner and cur_exp > ts:
                    return False
            self._db.query(
                'UPSERT type::record("qbo_oauth_tokens", $k) MERGE { lock_owner: $o, lock_expires_at: $e };',
                {"k": provider, "o": owner, "e": ts + ttl_seconds},
            ).execute()
            return True

    def release_refresh_lock(self, provider: str, owner: str) -> bool:
        with self._lock:
            res = self._db.query(
                'SELECT lock_owner FROM type::record("qbo_oauth_tokens", $k);',
                {"k": provider},
            ).execute()
            rows = _first_rows(res)
            if not rows or rows[0].get("lock_owner") != owner:
                return False
            self._db.query(
                'UPDATE type::record("qbo_oauth_tokens", $k) SET lock_owner = NONE, lock_expires_at = 0;',
                {"k": provider},
            ).execute()
            return True

    # --- api_quota_usage (75% alert, 85% pause background sync, 95% reserve approved writes) ---

    def record_api_call(
        self,
        period_key: str,
        tier: Literal["core", "coreplus"],
        count: int = 1,
    ) -> QuotaStatus:
        if count <= 0:
            raise ValueError("count must be positive")
        with self._lock:
            res = self._db.query(
                'SELECT core_calls, coreplus_calls FROM type::record("api_quota_usage", $k);',
                {"k": period_key},
            ).execute()
            rows = _first_rows(res)
            core_calls = int(rows[0].get("core_calls", 0)) if rows else 0
            coreplus_calls = int(rows[0].get("coreplus_calls", 0)) if rows else 0
            if tier == "core":
                core_calls += count
            else:
                coreplus_calls += count
            self._db.query(
                'UPSERT type::record("api_quota_usage", $k) CONTENT { period_key: $k, core_calls: $c, coreplus_calls: $cp, updated_at: $ts };',
                {"k": period_key, "c": core_calls, "cp": coreplus_calls, "ts": utc_now_iso()},
            ).execute()
        return self.get_quota_status(period_key)

    def get_quota_status(self, period_key: str, monthly_limit: int = 500_000) -> QuotaStatus:
        if monthly_limit <= 0:
            raise ValueError("monthly_limit must be positive")
        with self._lock:
            res = self._db.query(
                'SELECT core_calls, coreplus_calls FROM type::record("api_quota_usage", $k);',
                {"k": period_key},
            ).execute()
        rows = _first_rows(res)
        core_calls = int(rows[0].get("core_calls", 0)) if rows else 0
        coreplus_calls = int(rows[0].get("coreplus_calls", 0)) if rows else 0
        utilization_pct = (coreplus_calls / monthly_limit) * 100.0
        mode: QuotaMode
        if utilization_pct >= 100.0:
            mode = "hard_stop"
        elif utilization_pct >= 95.0:
            mode = "reserve_approved_writes_only"
        elif utilization_pct >= 85.0:
            mode = "pause_background_sync"
        elif utilization_pct >= 75.0:
            mode = "alert"
        else:
            mode = "normal"
        return QuotaStatus(
            core_calls=core_calls,
            coreplus_calls=coreplus_calls,
            monthly_limit=monthly_limit,
            utilization_pct=round(utilization_pct, 4),
            mode=mode,
        )

    # --- audit_log (append-only, protected by DEFINE EVENT) ---

    def append_audit(
        self,
        actor: str,
        action: str,
        target_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc = {
            "audit_id": f"aud_{uuid.uuid4().hex[:12]}",
            "actor": actor,
            "action": action,
            "target_id": target_id,
            "details": json.loads(json.dumps(details or {}, default=str)),
            "created_at": utc_now_iso(),
        }
        with self._lock:
            self._db.query(
                'CREATE type::record("audit_log", $k) CONTENT $doc;',
                {"k": doc["audit_id"], "doc": doc},
            ).execute()
        return doc

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            res = self._db.query(
                "SELECT * FROM audit_log ORDER BY created_at ASC LIMIT $lim;",
                {"lim": limit},
            ).execute()
        return [_strip_id(r) for r in _first_rows(res)]

    # --- agent_memory (backs SurrealSession) ---

    def get_memory_items(self, session_id: str, limit: int | None = None) -> list[Any]:
        with self._lock:
            res = self._db.query(
                'SELECT items FROM type::record("agent_memory", $k);',
                {"k": session_id},
            ).execute()
        rows = _first_rows(res)
        items = list(rows[0].get("items") or []) if rows else []
        if limit is not None:
            return items[-limit:] if limit > 0 else []
        return items

    def set_memory_items(self, session_id: str, items: list[Any]) -> None:
        with self._lock:
            self._db.query(
                'UPSERT type::record("agent_memory", $k) CONTENT { session_id: $k, items: $items, updated_at: $ts };',
                {"k": session_id, "items": list(items), "ts": utc_now_iso()},
            ).execute()

    def append_and_trim_memory_items(
        self,
        session_id: str,
        items: list[Any],
        *,
        max_items: int | None = None,
    ) -> list[Any]:
        with self._lock:
            merged = self.get_memory_items(session_id) + list(items)
            if max_items is not None and max_items > 0 and len(merged) > max_items:
                merged = merged[-max_items:]
            self.set_memory_items(session_id, merged)
            return merged

    def add_memory_items(self, session_id: str, items: list[Any]) -> None:
        self.append_and_trim_memory_items(session_id, items)

    def pop_memory_item(self, session_id: str) -> Any | None:
        with self._lock:
            existing = self.get_memory_items(session_id)
            if not existing:
                return None
            popped = existing.pop()
            self._db.query(
                'UPSERT type::record("agent_memory", $k) CONTENT { session_id: $k, items: $items, updated_at: $ts };',
                {"k": session_id, "items": existing, "ts": utc_now_iso()},
            ).execute()
            return popped

    def clear_memory(self, session_id: str) -> None:
        with self._lock:
            self._db.query(
                'DELETE type::record("agent_memory", $k);',
                {"k": session_id},
            ).execute()

    # --- knowledge_docs (vector RAG) ---

    def upsert_knowledge_doc(
        self,
        doc_id: str,
        title: str,
        content: str,
        embedding: list[float],
        category: str = "sop",
    ) -> dict[str, Any]:
        doc = {
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "embedding": [float(x) for x in embedding],
            "category": category,
            "updated_at": utc_now_iso(),
        }
        with self._lock:
            self._db.query(
                'UPSERT type::record("knowledge_docs", $k) CONTENT $doc;',
                {"k": doc_id, "doc": doc},
            ).execute()
        return doc

    def search_knowledge(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if category is not None:
                res = self._db.query(
                    "SELECT * FROM knowledge_docs WHERE category = $cat;",
                    {"cat": category},
                ).execute()
            else:
                res = self._db.query("SELECT * FROM knowledge_docs;").execute()
        scored: list[dict[str, Any]] = []
        for row in _first_rows(res):
            emb = row.get("embedding") or []
            score = _cosine_similarity(query_embedding, [float(x) for x in emb])
            item = _strip_id(row)
            item["score"] = score
            scored.append(item)
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]
