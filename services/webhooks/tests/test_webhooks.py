from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlencode

import httpx
from fastapi.testclient import TestClient
from openai import APIStatusError, InvalidWebhookSignatureError

from tlp_core.security import MAX_WEBHOOK_BYTES, compute_twilio_signature, sign_oauth_state
from tlp_core.store import Store
from tlp_core.tools import TLPToolContext
from tlp_openai_sip.agent import CallRegistry
from tlp_webhooks.app import create_app
from tlp_webhooks.settings import WebhookSettings


class _FakeWebhooks:
    def __init__(self, event: dict[str, Any] | None = None, fail_signature: bool = False) -> None:
        self._event = event
        self._fail_signature = fail_signature

    def unwrap(self, payload: bytes, headers: Any) -> dict[str, Any]:
        del payload, headers
        if self._fail_signature:
            raise InvalidWebhookSignatureError("bad signature")
        assert self._event is not None
        return self._event


class _FakeOpenAIClient:
    def __init__(
        self,
        *,
        event: dict[str, Any] | None = None,
        fail_signature: bool = False,
        accept_status: int = 200,
    ) -> None:
        self.webhooks = _FakeWebhooks(event=event, fail_signature=fail_signature)
        self._accept_status = accept_status
        self.accept_calls: list[str] = []

    async def post(self, path: str, *, body: dict[str, Any], cast_to: type) -> dict[str, Any]:
        del body, cast_to
        self.accept_calls.append(path)
        if self._accept_status == 404:
            req = httpx.Request("POST", f"https://api.openai.com/v1{path}")
            resp = httpx.Response(404, request=req)
            raise APIStatusError("not found", response=resp, body=None)
        return {"ok": True}


def _make_settings() -> WebhookSettings:
    return WebhookSettings(
        public_base_url="https://tlp-dev.5dlabs.ai",
        db_path=":memory:",
        oauth_state_secret="oauth-secret-123",
        twilio_auth_token="twilio-token-123",
        openai_api_key="test-key",
        openai_webhook_secret="whsec_test",
    )


def test_health_and_oauth_callbacks() -> None:
    cfg = _make_settings()
    store = Store(":memory:")
    client = TestClient(create_app(settings=cfg, store=store))

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    jobber_state = sign_oauth_state("jobber", cfg.oauth_state_secret)
    ok_jobber = client.get("/oauth/jobber/callback", params={"code": "abc", "state": jobber_state})
    assert ok_jobber.status_code == 200
    assert ok_jobber.json()["provider"] == "jobber"

    # Cross-provider state must fail
    bad_qbo = client.get("/oauth/qbo/callback", params={"code": "abc", "state": jobber_state})
    assert bad_qbo.status_code == 400

    qbo_state = sign_oauth_state("qbo", cfg.oauth_state_secret)
    ok_qbo = client.get("/oauth/qbo/callback", params={"code": "xyz", "state": qbo_state})
    assert ok_qbo.status_code == 200
    assert ok_qbo.json()["provider"] == "qbo"

    missing_code = client.get("/oauth/qbo/callback", params={"state": qbo_state})
    assert missing_code.status_code == 400


def test_twilio_sms_signature_allowlist_idempotency_and_size_cap() -> None:
    cfg = _make_settings()
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    client = TestClient(create_app(settings=cfg, store=store))

    url = f"{cfg.public_base_url}/webhooks/twilio/sms"
    params = {"From": "+14165550199", "Body": "Chimney cap done, 5 hrs", "MessageSid": "SM001"}
    sig = compute_twilio_signature(url, params, cfg.twilio_auth_token)

    # Missing / bad signature -> 401
    bad_resp = client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": "nope"})
    assert bad_resp.status_code == 401

    # Valid allowlisted worker -> 200 and creates draft
    ok_resp = client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": sig})
    assert ok_resp.status_code == 200

    # Duplicate MessageSid -> 200 idempotent no-op (no second draft)
    dup_resp = client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": sig})
    assert dup_resp.status_code == 200
    crew_audits = [a for a in store.list_audit_events() if a.action == "tool.log_crew_update_draft"]
    assert len(crew_audits) == 1

    # Unknown number -> silent 200 OK (no draft created)
    unknown_params = {"From": "+14165559999", "Body": "Random spam", "MessageSid": "SM002"}
    unknown_sig = compute_twilio_signature(url, unknown_params, cfg.twilio_auth_token)
    unknown_resp = client.post(
        "/webhooks/twilio/sms",
        content=urlencode(unknown_params),
        headers={"X-Twilio-Signature": unknown_sig},
    )
    assert unknown_resp.status_code == 200
    assert any(a.action == "webhook.twilio_sms.ignored_unknown_number" for a in store.list_audit_events())

    # Oversized body -> 413
    oversized = client.post("/webhooks/twilio/sms", content=b"x" * (MAX_WEBHOOK_BYTES + 1))
    assert oversized.status_code == 413


def test_openai_sip_webhook_headers_signature_dedupe_and_404() -> None:
    cfg = _make_settings()
    store = Store(":memory:")
    observed: list[tuple[str, str]] = []

    async def _fake_observer(call_id: str, _ctx: TLPToolContext, caller_phone: str) -> None:
        observed.append((call_id, caller_phone))
        await asyncio.sleep(0)

    event = {
        "type": "realtime.call.incoming",
        "data": {
            "call_id": "rtc_call_001",
            "sip_headers": [{"name": "From", "value": "<sip:+14165550123@pstn.twilio.com>"}],
        },
    }
    fake_openai = _FakeOpenAIClient(event=event)
    registry = CallRegistry()
    client = TestClient(
        create_app(
            settings=cfg,
            store=store,
            openai_client=fake_openai,  # type: ignore[arg-type]
            call_registry=registry,
            observer=_fake_observer,
        )
    )

    valid_headers = {
        "webhook-id": "wh_1",
        "webhook-timestamp": "1700000000",
        "webhook-signature": "v1,sig",
    }

    # Missing headers -> 400
    assert client.post("/webhooks/openai/sip", content=b"{}").status_code == 400

    # Oversized body -> 413
    assert (
        client.post(
            "/webhooks/openai/sip",
            content=b"a" * (MAX_WEBHOOK_BYTES + 1),
            headers=valid_headers,
        ).status_code
        == 413
    )

    # First delivery -> accepted
    r1 = client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r1.status_code == 200
    assert r1.json()["status"] == "accepted"
    assert fake_openai.accept_calls == ["/realtime/calls/rtc_call_001/accept"]
    assert observed == [("rtc_call_001", "+14165550123")]

    # Duplicate delivery -> deduplicated
    r2 = client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r2.status_code == 200
    assert r2.json()["status"] == "duplicate"
    assert len(fake_openai.accept_calls) == 1

    # Invalid signature -> 401
    bad_sig_client = TestClient(
        create_app(
            settings=cfg,
            store=Store(":memory:"),
            openai_client=_FakeOpenAIClient(fail_signature=True),  # type: ignore[arg-type]
        )
    )
    assert bad_sig_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers).status_code == 401

    # 404 stale call on accept -> returns 200 no-op
    stale_client = TestClient(
        create_app(
            settings=cfg,
            store=Store(":memory:"),
            openai_client=_FakeOpenAIClient(event=event, accept_status=404),  # type: ignore[arg-type]
        )
    )
    r404 = stale_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r404.status_code == 200
    assert r404.json()["status"] == "stale_call_ignored"
