"""Deterministic, role-scoped admin slash commands for managing users and phone lists.

Commands execute directly in Python without passing through an LLM, so untrusted
callers cannot prompt-inject allowlist or blocklist changes.

Supported commands (sender must be an active ``role="admin"`` worker or in ``admin_phones``):
- ``/user add <phone> <first_name> <last_name> [email] [role]``
- ``/user disable <phone>``
- ``/user remove <phone>``
- ``/user list``
- ``/block <phone> [reason...]``
- ``/unblock <phone>``
"""

from __future__ import annotations

import shlex
from typing import Any

from tlp_core.security import normalize_phone_e164
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore


def is_admin_caller(
    store: Store | SurrealStore,
    phone: str,
    *,
    admin_phones: set[str] | None = None,
) -> bool:
    normalized = normalize_phone_e164(phone)
    if not normalized:
        return False
    if admin_phones and normalized in admin_phones:
        return True
    worker = store.get_active_worker(normalized)
    return worker is not None and worker.role.lower() == "admin"


def handle_admin_slash_command(
    store: Store | SurrealStore,
    actor_phone: str,
    text: str,
    *,
    admin_phones: set[str] | None = None,
) -> dict[str, Any]:
    """Execute a scoped admin slash command deterministically and audit every attempt."""
    cleaned = text.strip()
    if not cleaned.startswith("/"):
        return {"handled": False}

    actor = normalize_phone_e164(actor_phone) or "unknown"
    if not is_admin_caller(store, actor_phone, admin_phones=admin_phones):
        store.append_audit(
            actor=actor,
            action="admin.slash.denied",
            target_id=None,
            details={"command": cleaned.split()[0]},
        )
        return {"handled": True, "ok": False, "error": "unauthorized_admin"}

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        return {"handled": True, "ok": False, "error": "invalid_syntax"}

    cmd = tokens[0].lower()

    if cmd == "/user" and len(tokens) >= 2:
        sub = tokens[1].lower()
        if sub == "list":
            workers = store.list_workers(include_inactive=True)
            return {
                "handled": True,
                "ok": True,
                "workers": [w.model_dump() for w in workers],
            }
        if sub == "add" and len(tokens) >= 5:
            phone = tokens[2]
            first_name = tokens[3]
            last_name = tokens[4]
            email = tokens[5] if len(tokens) >= 6 else ""
            role = tokens[6] if len(tokens) >= 7 else "crew"
            worker = store.upsert_worker(
                phone=phone,
                first_name=first_name,
                last_name=last_name,
                email=email,
                role=role,
                active=True,
            )
            store.append_audit(
                actor=actor,
                action="admin.user.added",
                target_id=worker.phone_e164,
                details={"name": worker.name, "email": worker.email, "role": worker.role},
            )
            return {"handled": True, "ok": True, "worker": worker.model_dump()}
        if sub == "disable" and len(tokens) >= 3:
            target = normalize_phone_e164(tokens[2])
            changed = store.deactivate_worker(target)
            store.append_audit(
                actor=actor,
                action="admin.user.disabled",
                target_id=target,
                details={"changed": changed},
            )
            return {"handled": True, "ok": changed, "phone_e164": target}
        if sub == "remove" and len(tokens) >= 3:
            target = normalize_phone_e164(tokens[2])
            changed = store.remove_worker(target)
            store.append_audit(
                actor=actor,
                action="admin.user.removed",
                target_id=target,
                details={"changed": changed},
            )
            return {"handled": True, "ok": changed, "phone_e164": target}
        return {"handled": True, "ok": False, "error": "invalid_user_command"}

    if cmd == "/block" and len(tokens) >= 2:
        reason = " ".join(tokens[2:]) if len(tokens) >= 3 else ""
        target = store.block_number(tokens[1], reason=reason, blocked_by=actor)
        store.append_audit(
            actor=actor,
            action="admin.number.blocked",
            target_id=target,
            details={"reason": reason},
        )
        return {"handled": True, "ok": True, "phone_e164": target}

    if cmd == "/unblock" and len(tokens) >= 2:
        target = normalize_phone_e164(tokens[1])
        changed = store.unblock_number(target)
        store.append_audit(
            actor=actor,
            action="admin.number.unblocked",
            target_id=target,
            details={"changed": changed},
        )
        return {"handled": True, "ok": changed, "phone_e164": target}

    return {"handled": True, "ok": False, "error": "unknown_command"}


__all__ = ["handle_admin_slash_command", "is_admin_caller"]
