"""Phase 4 external client interfaces (Gmail OAuth, Twilio RCS, Jobber GraphQL, QBO Canada).

Live network calls remain strictly gated until OAuth grants, secrets, and billing are approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tlp_core.surreal_store import SurrealStore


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
    """QuickBooks Online Canada client enforcing 75%/85%/95% CorePlus quota circuit breakers."""

    def __init__(
        self,
        store: SurrealStore,
        *,
        realm_id: str = "",
        monthly_limit: int = 500_000,
    ) -> None:
        self._store = store
        self.realm_id = realm_id
        self.monthly_limit = monthly_limit

    def can_issue_call(
        self,
        period_key: str,
        *,
        purpose: str = "background_sync",
    ) -> tuple[bool, str]:
        status = self._store.get_quota_status(period_key, monthly_limit=self.monthly_limit)
        if status.mode == "reserve_approved_writes_only" and purpose != "approved_write":
            return False, status.mode
        if status.mode == "pause_background_sync" and purpose == "background_sync":
            return False, status.mode
        return True, status.mode


__all__ = [
    "GmailConnector",
    "JobberGraphQLClient",
    "QboCanadaClient",
    "TwilioRcsClient",
]
