"""Phase 4 external client interfaces (Gmail OAuth, Twilio RCS, Jobber GraphQL, QBO Canada).

Live network calls remain strictly gated until OAuth grants, secrets, and billing are approved.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Literal

from tlp_core.surreal_store import SurrealStore

logger = logging.getLogger(__name__)
_VALID_QBO_PURPOSES: frozenset[str] = frozenset({"background_sync", "read", "approved_write"})


@dataclass(frozen=True)
class GmailConnector:
    """OAuth 2.0 Gmail connector interface (read threads + stage drafts; never sends unapproved)."""

    client_id: str = ""
    refresh_token: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.refresh_token)


@dataclass(frozen=True)
class TwilioRcsClient:
    """Twilio RCS Business Messaging client with automatic SMS/MMS fallback."""

    account_sid: str = ""
    auth_token: str = ""
    messaging_service_sid: str = ""
    rcs_sender_id: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.account_sid and self.auth_token and (self.messaging_service_sid or self.rcs_sender_id))

    def build_send_payload(
        self,
        *,
        to_phone: str,
        body: str,
        media_urls: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "to": to_phone,
            "body": body,
            "channel_preference": "rcs_with_sms_mms_fallback" if self.rcs_sender_id else "sms_mms",
        }
        if media_urls:
            payload["media_urls"] = list(media_urls)
        return payload


@dataclass(frozen=True)
class JobberGraphQLClient:
    """Jobber GraphQL client interface.

    ``timesheets_write_supported`` stays ``False`` until Jobber confirms API write mutations
    (ticket 1a2a3106bae1c8e1); otherwise timesheet writes route to the isolated-VM browser tool.
    """

    client_id: str = ""
    refresh_token: str = ""
    timesheets_write_supported: bool = False

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.refresh_token)


class QboCanadaClient:
    """QuickBooks Online Canada client enforcing 75%/85%/95%/100% CorePlus quota circuit breakers."""

    def __init__(
        self,
        store: SurrealStore,
        *,
        realm_id: str = "",
        monthly_limit: int = 500_000,
    ) -> None:
        if monthly_limit <= 0:
            raise ValueError("monthly_limit must be positive")
        self._store = store
        self.realm_id = realm_id
        self.monthly_limit = monthly_limit

    def can_issue_call(
        self,
        period_key: str,
        *,
        purpose: Literal["background_sync", "read", "approved_write"] = "background_sync",
        tier: Literal["core", "coreplus"] = "coreplus",
    ) -> tuple[bool, str]:
        if purpose not in _VALID_QBO_PURPOSES:
            raise ValueError(f"Unsupported QBO call purpose: {purpose!r}")
        if tier == "core":
            return True, "core_unmetered"
        status = self._store.get_quota_status(period_key, monthly_limit=self.monthly_limit)
        if status.mode == "hard_stop":
            return False, status.mode
        if status.mode == "reserve_approved_writes_only":
            return (purpose == "approved_write"), status.mode
        if status.mode == "pause_background_sync":
            return (purpose in {"read", "approved_write"}), status.mode
        if status.mode == "alert":
            logger.warning(
                "QBO CorePlus quota alert for %s: %.2f%% (%d/%d)",
                period_key,
                status.utilization_pct,
                status.coreplus_calls,
                status.monthly_limit,
            )
        return True, status.mode


__all__ = [
    "GmailConnector",
    "JobberGraphQLClient",
    "QboCanadaClient",
    "TwilioRcsClient",
]
