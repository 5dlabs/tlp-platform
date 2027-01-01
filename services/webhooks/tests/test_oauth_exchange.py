"""Offline MockTransport tests for OAuth authorization-code exchange and audit safety."""

from __future__ import annotations

import base64
import json
from typing import Literal
from urllib.parse import parse_qs

import httpx
import pytest

from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_webhooks.oauth_exchange import exchange_and_store_oauth_code

Provider = Literal["qbo", "jobber", "gmail"]


def _read_surreal_oauth_meta(store: SurrealStore, provider: str) -> dict[str, object]:
    res = store._db.query(
        'SELECT * FROM type::record("qbo_oauth_tokens", $k);',
        {"k": provider},
    ).execute()
    rows = res[0] if isinstance(res, list) and res and isinstance(res[0], list) else res
    assert isinstance(rows, list) and len(rows) == 1
    return dict(rows[0])


@pytest.mark.parametrize("provider", ["qbo", "jobber", "gmail"])
@pytest.mark.parametrize(
    ("client_id", "client_secret"),
    [
        ("", ""),
        ("configured-id", ""),
        ("", "configured-secret"),
    ],
)
async def test_unconfigured_credentials_fallback_makes_no_http_calls(
    provider: Provider,
    client_id: str,
    client_secret: str,
) -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    store = SurrealStore("mem://")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await exchange_and_store_oauth_code(
                provider,
                code="auth-code-123",
                redirect_uri=f"https://portal.threelittlepigsmasonry.ca/oauth/{provider}/callback",
                store=store,
                client_id=client_id,
                client_secret=client_secret,
                http_client=client,
            )
        assert result == {
            "ok": True,
            "exchanged": False,
            "reason": "credentials_not_configured",
        }
        assert called is False
        assert store.list_audit_events() == []
    finally:
        store.close()


async def test_qbo_exchange_persists_meta_and_never_leaks_secrets() -> None:
    captured: dict[str, object] = {}
    secret_access = "qbo-super-secret-access-token-xyz"
    secret_refresh = "qbo-super-secret-refresh-token-abc"
    secret_client = "qbo-super-secret-client-secret-999"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["form"] = parse_qs(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "access_token": secret_access,
                "refresh_token": secret_refresh,
                "expires_in": 3600,
                "token_type": "bearer",
            },
        )

    store = SurrealStore("mem://")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await exchange_and_store_oauth_code(
                "qbo",
                code="qbo-auth-code",
                redirect_uri="https://portal.threelittlepigsmasonry.ca/oauth/qbo/callback",
                store=store,
                client_id="qbo-cid",
                client_secret=secret_client,
                realm_id="934145000001",
                http_client=client,
            )

        assert result == {
            "ok": True,
            "exchanged": True,
            "provider": "qbo",
            "realm_id": "934145000001",
            "expires_in": 3600,
        }
        assert captured["url"] == "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer"
        expected_auth = "Basic " + base64.b64encode(f"qbo-cid:{secret_client}".encode()).decode("ascii")
        assert captured["auth"] == expected_auth
        form = captured["form"]
        assert isinstance(form, dict)
        assert form["grant_type"] == ["authorization_code"]
        assert form["code"] == ["qbo-auth-code"]

        meta = _read_surreal_oauth_meta(store, "qbo")
        assert meta["provider"] == "qbo"
        assert meta["token_ref"] == "qbo:934145000001"
        assert int(meta["expires_at"]) > int(meta["last_refresh_at"])

        audits = store.list_audit_events()
        assert len(audits) == 1
        assert audits[0]["action"] == "oauth.qbo.token_exchanged"
        assert audits[0]["target_id"] == "934145000001"
        serialized = json.dumps({"result": result, "audits": audits, "meta": meta}, default=str)
        for secret in (secret_access, secret_refresh, secret_client, "access_token", "refresh_token"):
            assert secret not in serialized
    finally:
        store.close()


async def test_jobber_exchange_persists_meta_and_never_leaks_secrets() -> None:
    captured: dict[str, object] = {}
    secret_access = "jobber-super-secret-access-token-xyz"
    secret_refresh = "jobber-super-secret-refresh-token-abc"
    secret_client = "jobber-super-secret-client-secret-999"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["form"] = parse_qs(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "access_token": secret_access,
                "refresh_token": secret_refresh,
                "expires_in": 7200,
            },
        )

    store = SurrealStore("mem://")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await exchange_and_store_oauth_code(
                "jobber",
                code="jobber-auth-code",
                redirect_uri="https://portal.threelittlepigsmasonry.ca/oauth/jobber/callback",
                store=store,
                client_id="jobber-cid",
                client_secret=secret_client,
                http_client=client,
            )

        assert result == {
            "ok": True,
            "exchanged": True,
            "provider": "jobber",
            "realm_id": "",
            "expires_in": 7200,
        }
        assert captured["url"] == "https://api.getjobber.com/api/oauth/token"
        form = captured["form"]
        assert isinstance(form, dict)
        assert form["grant_type"] == ["authorization_code"]
        assert form["client_id"] == ["jobber-cid"]
        assert form["code"] == ["jobber-auth-code"]

        meta = _read_surreal_oauth_meta(store, "jobber")
        assert meta["provider"] == "jobber"
        assert meta["token_ref"] == "jobber:default"
        assert int(meta["expires_at"]) - int(meta["last_refresh_at"]) == 7200

        audits = store.list_audit_events()
        assert len(audits) == 1
        assert audits[0]["action"] == "oauth.jobber.token_exchanged"
        serialized = json.dumps({"result": result, "audits": audits, "meta": meta}, default=str)
        for secret in (secret_access, secret_refresh, secret_client, "access_token", "refresh_token"):
            assert secret not in serialized
    finally:
        store.close()


async def test_gmail_exchange_persists_meta_and_never_leaks_secrets() -> None:
    captured: dict[str, object] = {}
    secret_access = "gmail-super-secret-access-token-xyz"
    secret_refresh = "gmail-super-secret-refresh-token-abc"
    secret_client = "gmail-super-secret-client-secret-999"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["form"] = parse_qs(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "access_token": secret_access,
                "refresh_token": secret_refresh,
                "expires_in": 3599,
                "scope": "https://www.googleapis.com/auth/gmail.readonly",
            },
        )

    store = SurrealStore("mem://")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await exchange_and_store_oauth_code(
                "gmail",
                code="gmail-auth-code",
                redirect_uri="https://portal.threelittlepigsmasonry.ca/oauth/gmail/callback",
                store=store,
                client_id="gmail-cid",
                client_secret=secret_client,
                http_client=client,
            )

        assert result == {
            "ok": True,
            "exchanged": True,
            "provider": "gmail",
            "realm_id": "",
            "expires_in": 3599,
        }
        assert captured["url"] == "https://oauth2.googleapis.com/token"
        form = captured["form"]
        assert isinstance(form, dict)
        assert form["grant_type"] == ["authorization_code"]
        assert form["client_id"] == ["gmail-cid"]
        assert form["code"] == ["gmail-auth-code"]

        meta = _read_surreal_oauth_meta(store, "gmail")
        assert meta["provider"] == "gmail"
        assert meta["token_ref"] == "gmail:default"
        assert int(meta["expires_at"]) - int(meta["last_refresh_at"]) == 3599

        audits = store.list_audit_events()
        assert len(audits) == 1
        assert audits[0]["action"] == "oauth.gmail.token_exchanged"
        serialized = json.dumps({"result": result, "audits": audits, "meta": meta}, default=str)
        for secret in (secret_access, secret_refresh, secret_client, "access_token", "refresh_token"):
            assert secret not in serialized
    finally:
        store.close()


@pytest.mark.parametrize("provider", ["qbo", "jobber", "gmail"])
async def test_sqlite_store_exchange_audits_without_leaking_secrets(provider: Provider) -> None:
    secret_access = f"{provider}-sqlite-secret-access"
    secret_refresh = f"{provider}-sqlite-secret-refresh"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": secret_access,
                "refresh_token": secret_refresh,
                "expires_in": 1800,
            },
        )

    store = Store(":memory:")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await exchange_and_store_oauth_code(
                provider,
                code="code-123",
                redirect_uri=f"https://portal.threelittlepigsmasonry.ca/oauth/{provider}/callback",
                store=store,
                client_id="cid-123",
                client_secret="csec-123",
                realm_id="realm-1" if provider == "qbo" else "",
                http_client=client,
            )

        assert result["ok"] is True
        assert result["exchanged"] is True
        assert result["expires_in"] == 1800

        audits = store.list_audit_events()
        assert len(audits) == 1
        assert audits[0].action == f"oauth.{provider}.token_exchanged"
        assert audits[0].details["meta_persisted"] is False
        serialized = json.dumps(audits[0].model_dump(), default=str)
        for secret in (secret_access, secret_refresh, "access_token", "refresh_token"):
            assert secret not in serialized
    finally:
        store.close()


async def test_invalid_provider_raises_value_error() -> None:
    store = Store(":memory:")
    try:
        with pytest.raises(ValueError, match="Unsupported OAuth provider"):
            await exchange_and_store_oauth_code(
                "unknown",  # type: ignore[arg-type]
                code="code",
                redirect_uri="https://example.com/cb",
                store=store,
                client_id="cid",
                client_secret="csec",
            )
    finally:
        store.close()
