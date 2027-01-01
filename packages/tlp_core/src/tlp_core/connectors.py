"""Phase 4 external client interfaces (Gmail OAuth, Twilio RCS, Jobber GraphQL, QBO Canada).

Live network calls remain strictly gated until OAuth grants, secrets, and billing are approved.
All async transport methods accept an optional injectable ``httpx.AsyncClient`` for offline testing.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from email.message import EmailMessage
import hashlib
import logging
import time
from typing import Any, Literal
import uuid

import httpx

from tlp_core.surreal_store import SurrealStore

logger = logging.getLogger(__name__)
_VALID_QBO_PURPOSES: frozenset[str] = frozenset({"background_sync", "read", "approved_write"})

_GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"

_TWILIO_API_BASE = "https://api.twilio.com/2010-04-01"

_JOBBER_OAUTH_TOKEN_URL = "https://api.getjobber.com/api/oauth/token"
_JOBBER_GRAPHQL_URL = "https://api.getjobber.com/api/graphql"
_JOBBER_GRAPHQL_VERSION = "2025-01-20"
_JOBBER_ACTIVE_JOBS_QUERY = """
query ListActiveJobs($first: Int!) {
  jobs(first: $first, filter: { status: ACTIVE }) {
    nodes {
      id
      jobNumber
      title
      jobStatus
      client {
        id
        name
      }
    }
  }
}
""".strip()

_QBO_OAUTH_TOKEN_URL = "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer"
_QBO_PRODUCTION_API_BASE = "https://quickbooks.api.intuit.com/v3/company"
_QBO_SANDBOX_API_BASE = "https://sandbox-quickbooks.api.intuit.com/v3/company"
_QBO_INVOICES_QUERY = "SELECT * FROM Invoice ORDERBY MetaData.LastUpdatedTime DESC MAXRESULTS 100"


@asynccontextmanager
async def _http_client(client: httpx.AsyncClient | None) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an injected httpx.AsyncClient without closing it, or manage a temporary one."""
    if client is not None:
        yield client
        return
    async with httpx.AsyncClient(timeout=30.0) as managed:
        yield managed


@dataclass(frozen=True)
class GmailConnector:
    """OAuth 2.0 Gmail connector interface (read threads + stage drafts; never sends unapproved)."""

    client_id: str = ""
    refresh_token: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.refresh_token)

    async def exchange_oauth_code(
        self,
        code: str,
        redirect_uri: str,
        client_secret: str,
        client: httpx.AsyncClient | None = None,
        *,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        cid = client_id or self.client_id
        if not cid or not client_secret or not code or not redirect_uri:
            raise ValueError("client_id, client_secret, code, and redirect_uri are required")
        async with _http_client(client) as http:
            resp = await http.post(
                _GOOGLE_OAUTH_TOKEN_URL,
                headers={"Accept": "application/json"},
                data={
                    "client_id": cid,
                    "client_secret": client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def list_recent_threads(
        self,
        access_token: str,
        query: str = "",
        max_results: int = 10,
        client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, Any]]:
        if not access_token:
            raise ValueError("access_token is required")
        if max_results <= 0 or max_results > 100:
            raise ValueError("max_results must be between 1 and 100")
        params: dict[str, Any] = {"maxResults": max_results}
        if query:
            params["q"] = query
        async with _http_client(client) as http:
            resp = await http.get(
                f"{_GMAIL_API_BASE}/threads",
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
                params=params,
            )
            resp.raise_for_status()
            payload = resp.json()
            return list(payload.get("threads", []))

    async def create_gmail_draft(
        self,
        access_token: str,
        to_email: str,
        subject: str,
        body: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Stage a Gmail draft only. Never sends live email messages."""
        if not access_token or not to_email or not subject:
            raise ValueError("access_token, to_email, and subject are required")
        if "\r" in to_email or "\n" in to_email or "\r" in subject or "\n" in subject:
            raise ValueError("Header values must not contain CR/LF characters")
        msg = EmailMessage()
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        async with _http_client(client) as http:
            resp = await http.post(
                f"{_GMAIL_API_BASE}/drafts",
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
                json={"message": {"raw": raw}},
            )
            resp.raise_for_status()
            return dict(resp.json())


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

    async def send_message(
        self,
        to_phone: str,
        body: str,
        media_urls: list[str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        if not self.is_configured:
            raise ValueError("TwilioRcsClient is not configured")
        if not to_phone:
            raise ValueError("to_phone is required")
        form_data: dict[str, str | list[str]] = {
            "To": to_phone,
            "Body": body,
        }
        if self.messaging_service_sid:
            form_data["MessagingServiceSid"] = self.messaging_service_sid
        else:
            form_data["From"] = self.rcs_sender_id
        if media_urls:
            form_data["MediaUrl"] = list(media_urls)
        endpoint = f"{_TWILIO_API_BASE}/Accounts/{self.account_sid}/Messages.json"
        async with _http_client(client) as http:
            resp = await http.post(
                endpoint,
                data=form_data,
                auth=(self.account_sid, self.auth_token),
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def fetch_media_bytes(
        self,
        media_url: str,
        max_bytes: int = 10_485_760,
        client: httpx.AsyncClient | None = None,
    ) -> tuple[bytes, str, str]:
        if not media_url or not media_url.startswith("https://"):
            raise ValueError("media_url must be a valid https:// URL")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        auth = (self.account_sid, self.auth_token) if (self.account_sid and self.auth_token) else None
        async with _http_client(client) as http:
            async with http.stream("GET", media_url, auth=auth, follow_redirects=True) as resp:
                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = 0
                    if declared_size > max_bytes:
                        raise ValueError(f"Media content-length {declared_size} exceeds max_bytes {max_bytes}")
                buf = bytearray()
                hasher = hashlib.sha256()
                async for chunk in resp.aiter_bytes():
                    if len(buf) + len(chunk) > max_bytes:
                        raise ValueError(f"Media stream exceeds max_bytes limit ({max_bytes})")
                    buf.extend(chunk)
                    hasher.update(chunk)
                raw_ct = resp.headers.get("content-type", "application/octet-stream")
                content_type = raw_ct.split(";", 1)[0].strip().lower() or "application/octet-stream"
                return bytes(buf), content_type, hasher.hexdigest()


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

    async def exchange_oauth_code(
        self,
        code: str,
        redirect_uri: str,
        client_secret: str,
        client: httpx.AsyncClient | None = None,
        *,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        cid = client_id or self.client_id
        if not cid or not client_secret or not code or not redirect_uri:
            raise ValueError("client_id, client_secret, code, and redirect_uri are required")
        async with _http_client(client) as http:
            resp = await http.post(
                _JOBBER_OAUTH_TOKEN_URL,
                headers={"Accept": "application/json"},
                data={
                    "client_id": cid,
                    "client_secret": client_secret,
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def graphql_query(
        self,
        access_token: str,
        query: str,
        variables: dict[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        if not access_token or not query:
            raise ValueError("access_token and query are required")
        async with _http_client(client) as http:
            resp = await http.post(
                _JOBBER_GRAPHQL_URL,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "X-JOBBER-GRAPHQL-VERSION": _JOBBER_GRAPHQL_VERSION,
                },
                json={"query": query, "variables": variables or {}},
            )
            resp.raise_for_status()
            payload = dict(resp.json())
            if payload.get("errors"):
                raise RuntimeError(f"Jobber GraphQL errors: {payload['errors']}")
            return payload

    async def list_active_jobs(
        self,
        access_token: str,
        client: httpx.AsyncClient | None = None,
        *,
        first: int = 25,
    ) -> list[dict[str, Any]]:
        if first <= 0 or first > 100:
            raise ValueError("first must be between 1 and 100")
        payload = await self.graphql_query(
            access_token,
            _JOBBER_ACTIVE_JOBS_QUERY,
            variables={"first": first},
            client=client,
        )
        jobs = payload.get("data", {}).get("jobs", {})
        return list(jobs.get("nodes", []))


class QboCanadaClient:
    """QuickBooks Online Canada client enforcing 75%/85%/95%/100% CorePlus quota circuit breakers."""

    def __init__(
        self,
        store: SurrealStore,
        *,
        realm_id: str = "",
        monthly_limit: int = 500_000,
        refresh_token: str = "",
        environment: Literal["production", "sandbox"] = "production",
    ) -> None:
        if monthly_limit <= 0:
            raise ValueError("monthly_limit must be positive")
        self._store = store
        self.realm_id = realm_id
        self.monthly_limit = monthly_limit
        self.refresh_token = refresh_token
        self.environment = environment

    @property
    def _api_base_url(self) -> str:
        if self.environment == "sandbox":
            return _QBO_SANDBOX_API_BASE
        return _QBO_PRODUCTION_API_BASE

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

    async def exchange_oauth_code(
        self,
        code: str,
        redirect_uri: str,
        client_id: str,
        client_secret: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        if not code or not redirect_uri or not client_id or not client_secret:
            raise ValueError("code, redirect_uri, client_id, and client_secret are required")
        async with _http_client(client) as http:
            resp = await http.post(
                _QBO_OAUTH_TOKEN_URL,
                auth=(client_id, client_secret),
                headers={"Accept": "application/json"},
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
            )
            resp.raise_for_status()
            tokens = dict(resp.json())
        now = int(time.time())
        if tokens.get("refresh_token"):
            self.refresh_token = str(tokens["refresh_token"])
        self._store.save_oauth_tokens_meta(
            "qbo",
            expires_at=now + int(tokens.get("expires_in", 3600)),
            last_refresh_at=now,
            token_ref=f"qbo:{self.realm_id or 'default'}",
        )
        return tokens

    async def refresh_tokens_single_flight(
        self,
        client_id: str,
        client_secret: str,
        client: httpx.AsyncClient | None = None,
        *,
        refresh_token: str | None = None,
        lock_owner: str | None = None,
        lock_ttl_seconds: int = 30,
    ) -> dict[str, Any]:
        if not client_id or not client_secret:
            raise ValueError("client_id and client_secret are required")
        token_to_use = refresh_token or self.refresh_token
        if not token_to_use:
            raise ValueError("refresh_token is required")
        owner = lock_owner or f"qbo-refresh-{uuid.uuid4().hex[:12]}"
        if not self._store.acquire_refresh_lock("qbo", owner, ttl_seconds=lock_ttl_seconds):
            raise RuntimeError("QBO OAuth refresh already in progress (single-flight lock held)")
        try:
            async with _http_client(client) as http:
                resp = await http.post(
                    _QBO_OAUTH_TOKEN_URL,
                    auth=(client_id, client_secret),
                    headers={"Accept": "application/json"},
                    data={
                        "grant_type": "refresh_token",
                        "refresh_token": token_to_use,
                    },
                )
                resp.raise_for_status()
                tokens = dict(resp.json())
            now = int(time.time())
            if tokens.get("refresh_token"):
                self.refresh_token = str(tokens["refresh_token"])
            self._store.save_oauth_tokens_meta(
                "qbo",
                expires_at=now + int(tokens.get("expires_in", 3600)),
                last_refresh_at=now,
                token_ref=f"qbo:{self.realm_id or 'default'}",
            )
            return tokens
        finally:
            self._store.release_refresh_lock("qbo", owner)

    async def query_invoices(
        self,
        access_token: str,
        period_key: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        allowed, mode = self.can_issue_call(period_key, purpose="read", tier="coreplus")
        if not allowed:
            raise RuntimeError(f"QBO CorePlus read blocked by quota circuit breaker: {mode}")
        if not self.realm_id or not access_token:
            raise ValueError("realm_id and access_token are required")
        url = f"{self._api_base_url}/{self.realm_id}/query"
        async with _http_client(client) as http:
            resp = await http.get(
                url,
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
                params={"query": _QBO_INVOICES_QUERY, "minorversion": "75"},
            )
            self._store.record_api_call(period_key, "coreplus", 1)
            resp.raise_for_status()
            return dict(resp.json())

    async def create_bill_draft(
        self,
        access_token: str,
        period_key: str,
        bill_payload: dict[str, Any],
        request_id: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        allowed, mode = self.can_issue_call(period_key, purpose="approved_write", tier="coreplus")
        if not allowed:
            raise RuntimeError(f"QBO CorePlus write blocked by quota circuit breaker: {mode}")
        if not self.realm_id or not access_token or not request_id:
            raise ValueError("realm_id, access_token, and request_id are required")
        if not bill_payload:
            raise ValueError("bill_payload must be non-empty")
        url = f"{self._api_base_url}/{self.realm_id}/bill"
        async with _http_client(client) as http:
            resp = await http.post(
                url,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                params={"requestid": request_id, "minorversion": "75"},
                json=bill_payload,
            )
            self._store.record_api_call(period_key, "coreplus", 1)
            resp.raise_for_status()
            return dict(resp.json())


__all__ = [
    "GmailConnector",
    "JobberGraphQLClient",
    "QboCanadaClient",
    "TwilioRcsClient",
]
