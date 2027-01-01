"""OAuth 2.0 authorization-code exchange helper for QBO, Jobber, and Gmail callbacks.

Exchanges authorization codes via the typed connectors in ``tlp_core.connectors``,
persists non-secret token metadata/expiry in ``SurrealStore`` when available,
and records an immutable audit event without ever logging secret tokens.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx

from tlp_core.connectors import GmailConnector, JobberGraphQLClient, QboCanadaClient
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore

OAuthProvider = Literal["qbo", "jobber", "gmail"]
_VALID_PROVIDERS: frozenset[str] = frozenset({"qbo", "jobber", "gmail"})


class _NoopOAuthMetaStore:
    """Minimal shim allowing QboCanadaClient.exchange_oauth_code to run with SQLite Store."""

    def save_oauth_tokens_meta(
        self,
        provider: str,
        *,
        expires_at: int,
        last_refresh_at: int,
        token_ref: str,
    ) -> None:
        return None


async def exchange_and_store_oauth_code(
    provider: OAuthProvider,
    code: str,
    redirect_uri: str,
    *,
    store: Store | SurrealStore,
    client_id: str,
    client_secret: str,
    realm_id: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Exchange an OAuth authorization code and persist non-secret metadata + audit row."""
    if provider not in _VALID_PROVIDERS:
        raise ValueError(f"Unsupported OAuth provider: {provider!r}")

    if not client_id or not client_secret:
        return {"ok": True, "exchanged": False, "reason": "credentials_not_configured"}

    if provider == "qbo":
        qbo_store: Any = store if isinstance(store, SurrealStore) else _NoopOAuthMetaStore()
        qbo_client = QboCanadaClient(qbo_store, realm_id=realm_id)
        tokens = await qbo_client.exchange_oauth_code(
            code,
            redirect_uri,
            client_id,
            client_secret,
            client=http_client,
        )
    elif provider == "jobber":
        jobber_client = JobberGraphQLClient(client_id=client_id)
        tokens = await jobber_client.exchange_oauth_code(
            code,
            redirect_uri,
            client_secret,
            client=http_client,
        )
    else:
        gmail_client = GmailConnector(client_id=client_id)
        tokens = await gmail_client.exchange_oauth_code(
            code,
            redirect_uri,
            client_secret,
            client=http_client,
        )

    raw_expires = tokens.get("expires_in")
    expires_in = int(raw_expires) if raw_expires is not None else 3600
    now = int(time.time())
    token_ref = f"{provider}:{realm_id or 'default'}"

    is_surreal = isinstance(store, SurrealStore)
    if is_surreal and provider != "qbo":
        store.save_oauth_tokens_meta(
            provider,
            expires_at=now + expires_in,
            last_refresh_at=now,
            token_ref=token_ref,
        )

    store.append_audit(
        actor="oauth_exchange",
        action=f"oauth.{provider}.token_exchanged",
        target_id=realm_id or None,
        details={
            "provider": provider,
            "realm_id": realm_id,
            "expires_in": expires_in,
            "token_ref": token_ref,
            "meta_persisted": is_surreal,
        },
    )

    return {
        "ok": True,
        "exchanged": True,
        "provider": provider,
        "realm_id": realm_id,
        "expires_in": expires_in,
    }


__all__ = ["OAuthProvider", "exchange_and_store_oauth_code"]
