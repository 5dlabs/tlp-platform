"""Consent-bound integrations. Provider clients and secret storage belong to the host."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException
from tlp_core.models import IntakeEvent
from tlp_core.security import sign_oauth_state, verify_oauth_state
from tlp_core.surreal_store import SurrealStore

READ_ONLY = "https://www.googleapis.com/auth/gmail.readonly"


@dataclass
class GmailOAuth:
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str
    state_secret: str = field(repr=False)
    http: httpx.AsyncClient = field(repr=False)
    save_tokens: Callable[[dict], Awaitable[None]] = field(repr=False)

    def authorization_url(self) -> str:
        """Generate only inside a trusted office session, never via a public start endpoint."""
        return "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "scope": READ_ONLY,
                "response_type": "code",
                "access_type": "offline",
                "state": sign_oauth_state("gmail", self.state_secret),
            }
        )

    async def complete(self, store: SurrealStore, state: str, code: str) -> None:
        if not code or not verify_oauth_state(state, "gmail", self.state_secret):
            raise HTTPException(400, "Invalid Gmail callback")
        _, replay = store.record_intake_event(
            IntakeEvent(source="gmail_oauth", external_id=sha256(state.encode()).hexdigest())
        )
        if replay:
            raise HTTPException(409, "Already redeemed")
        try:
            response = await self.http.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": self.redirect_uri,
                    "code": code,
                    "grant_type": "authorization_code",
                },
                timeout=10,
                follow_redirects=False,
            )
            response.raise_for_status()
            tokens = response.json()
            if not tokens.get("access_token") or tokens.get("scope", "").split() != [READ_ONLY]:
                raise ValueError("Invalid token or scope")
            await self.save_tokens(tokens)
        except Exception:  # noqa: BLE001 - Prevent provider and vault errors from exposing credentials.
            raise HTTPException(502, "Gmail connection failed. Restart authorization.") from None
        store.append_audit(
            actor="oauth_callback", action="oauth.gmail.connected", target_id=None, details={}
        )


def stage_gmail(store: SurrealStore, message_id: str, body: str) -> str:
    """Accept a trusted mailbox reader's plain-text excerpt for asynchronous review."""
    if not message_id.strip() or not body.strip():
        raise ValueError("Missing message ID or body")
    row = store.create_draft(
        "inbox",
        {"channel": "gmail", "body": body[:2000]},
        "",
        dedup_key="gmail:" + message_id,
        reject_changes=True,
        audit_actor="gmail_reader",
    )
    return row["draft_id"]


async def deliver_rcs(
    store: SurrealStore, draft_id: str, expected_hash: str, *, service_sid: str, consent_check, send
) -> str:
    """The injected sender accepts Twilio form fields and returns a Message SID."""
    row = store.get_draft(draft_id)
    if not service_sid or not row or row["draft_type"] != "rcs_message" or row["state"] != "approved":
        raise PermissionError("Approved RCS draft and messaging service required")
    data = row["payload"]
    phone = data["phone"]
    job = store.get_job(data["job_number"])
    if (
        not job
        or job.customer_phone_e164 != phone
        or store.is_blocked(phone)
        or consent_check(phone, data["consent_ref"]) is not True
    ):
        raise PermissionError("Unavailable destination or missing consent")

    def transition(state):
        store.transition_draft(
            draft_id,
            expected_content_hash=expected_hash,
            new_state=state,
            actor="rcs_worker",
            actor_role="system_worker",
        )

    transition("posting")
    try:
        sid = await send(MessagingServiceSid=service_sid, To="rcs:" + phone, Body=data["reason"])
        if not sid:
            raise ValueError("Missing receipt")
    except Exception:
        transition("failed_retryable")
        raise
    transition("posted")
    return sid
