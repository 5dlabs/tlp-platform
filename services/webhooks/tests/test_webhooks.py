from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

import httpx
from fastapi.testclient import TestClient
from openai import InvalidWebhookSignatureError, NotFoundError
from openai.types.webhooks.realtime_call_incoming_webhook_event import (
    RealtimeCallIncomingWebhookEvent,
)

from tlp_core.security import MAX_WEBHOOK_BYTES, compute_twilio_signature, sign_oauth_state
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_openai_sip.agent import CallRegistry
from tlp_webhooks.app import create_app
from tlp_webhooks.settings import WebhookSettings


def _make_sip_event(
    call_id: str = "rtc_call_001",
    from_uri: str = "<sip:+14165550123@pstn.twilio.com>",
    to_uri: str = "<sip:+14165550001@sip.api.openai.com>",
) -> RealtimeCallIncomingWebhookEvent:
    return RealtimeCallIncomingWebhookEvent.model_validate(
        {
            "id": f"evt_{call_id}",
            "created_at": 1700000000,
            "type": "realtime.call.incoming",
            "data": {
                "call_id": call_id,
                "sip_headers": [
                    {"name": "From", "value": from_uri},
                    {"name": "To", "value": to_uri},
                ],
            },
        }
    )


class _FakeWebhooks:
    def __init__(
        self,
        event: RealtimeCallIncomingWebhookEvent | None = None,
        fail_signature: bool = False,
    ) -> None:
        self._event = event
        self._fail_signature = fail_signature

    def unwrap(self, payload: bytes, headers: Any) -> RealtimeCallIncomingWebhookEvent:
        del payload, headers
        if self._fail_signature:
            raise InvalidWebhookSignatureError("bad signature")
        assert self._event is not None
        return self._event


class _FakeCallsAPI:
    def __init__(self, *, accept_mode: str = "ok") -> None:
        self.accept_mode = accept_mode  # "ok", "404", "error_once"
        self.accept_calls: list[str] = []
        self.reject_calls: list[tuple[str, int]] = []
        self.refer_calls: list[tuple[str, str]] = []

    async def accept(self, call_id: str, **kwargs: Any) -> None:
        del kwargs
        self.accept_calls.append(call_id)
        if self.accept_mode == "404":
            req = httpx.Request("POST", f"https://api.openai.com/v1/realtime/calls/{call_id}/accept")
            resp = httpx.Response(404, request=req)
            raise NotFoundError("not found", response=resp, body=None)
        if self.accept_mode == "error_once":
            self.accept_mode = "ok"
            raise RuntimeError("transient upstream 500")

    async def reject(self, call_id: str, *, status_code: int = 603) -> None:
        self.reject_calls.append((call_id, status_code))

    async def refer(self, call_id: str, *, target_uri: str) -> None:
        self.refer_calls.append((call_id, target_uri))


class _FakeRealtimeNamespace:
    def __init__(self, calls: _FakeCallsAPI) -> None:
        self.calls = calls


class _FakeOpenAIClient:
    def __init__(
        self,
        *,
        event: RealtimeCallIncomingWebhookEvent | None = None,
        fail_signature: bool = False,
        accept_mode: str = "ok",
    ) -> None:
        self.webhooks = _FakeWebhooks(event=event, fail_signature=fail_signature)
        self.calls_api = _FakeCallsAPI(accept_mode=accept_mode)
        self.realtime = _FakeRealtimeNamespace(self.calls_api)


def _make_settings(**overrides: Any) -> WebhookSettings:
    defaults: dict[str, Any] = {
        "public_base_url": "https://portal.threelittlepigsmasonry.ca",
        "db_path": ":memory:",
        "oauth_state_secret": "oauth-secret-123",
        "twilio_auth_token": "twilio-token-123",
        "openai_api_key": "test-key",
        "openai_webhook_secret": "whsec_test",
        "crew_phone_number": "+14165550999",
    }
    defaults.update(overrides)
    return WebhookSettings(**defaults)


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

    assert client.get("/oauth/qbo/callback", params={"code": "abc", "state": jobber_state}).status_code == 400
    assert client.get("/oauth/jobber/callback", params={"code": "abc", "state": "jobber.9999999999.n.é"}).status_code == 400

    qbo_state = sign_oauth_state("qbo", cfg.oauth_state_secret)
    ok_qbo = client.get("/oauth/qbo/callback", params={"code": "xyz", "state": qbo_state})
    assert ok_qbo.status_code == 200
    assert ok_qbo.json()["provider"] == "qbo"

    assert client.get("/oauth/qbo/callback", params={"state": qbo_state}).status_code == 400


def test_twilio_sms_security_validation_blocklist_and_repeated_keys() -> None:
    cfg = _make_settings()
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    store.block_number("+14165550666", reason="spam")
    client = TestClient(create_app(settings=cfg, store=store))

    url = f"{cfg.public_base_url}/webhooks/twilio/sms"
    params = {"From": "+14165550199", "Body": "Chimney cap done, 5 hrs", "MessageSid": "SM001"}
    sig = compute_twilio_signature(url, params, cfg.twilio_auth_token)

    # Missing signature header -> 401
    assert client.post("/webhooks/twilio/sms", content=urlencode(params)).status_code == 401
    # Bad signature -> 401
    assert client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": "nope"}).status_code == 401
    # Non-ASCII signature byte -> 401 (never 500)
    assert client.post("/webhooks/twilio/sms", content=urlencode(params), headers=[(b"x-twilio-signature", b"\xff")]).status_code == 401

    # Valid allowlisted worker -> 200 and creates draft
    assert client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": sig}).status_code == 200

    # Duplicate MessageSid -> 200 idempotent no-op
    assert client.post("/webhooks/twilio/sms", content=urlencode(params), headers={"X-Twilio-Signature": sig}).status_code == 200
    crew_audits = [a for a in store.list_audit_events() if a.action == "tool.log_crew_update_draft"]
    assert len(crew_audits) == 1

    # Short body ("ok") -> 200 (never 500) and audited as rejected_invalid
    short_params = {"From": "+14165550199", "Body": "ok", "MessageSid": "SM_SHORT"}
    short_sig = compute_twilio_signature(url, short_params, cfg.twilio_auth_token)
    short_resp = client.post("/webhooks/twilio/sms", content=urlencode(short_params), headers={"X-Twilio-Signature": short_sig})
    assert short_resp.status_code == 200
    assert any(a.action == "webhook.twilio_sms.rejected_invalid" for a in store.list_audit_events())

    # Repeated form keys verified cleanly
    rep_pairs = [("From", "+14165550199"), ("Body", "Repointed wall"), ("MessageSid", "SM_REP"), ("Tag", "b"), ("Tag", "a")]
    rep_sig = compute_twilio_signature(url, rep_pairs, cfg.twilio_auth_token)
    rep_resp = client.post("/webhooks/twilio/sms", content=urlencode(rep_pairs), headers={"X-Twilio-Signature": rep_sig})
    assert rep_resp.status_code == 200

    # Blocked sender -> silent 200 and audited
    blk_params = {"From": "+14165550666", "Body": "Spam", "MessageSid": "SM_BLK"}
    blk_sig = compute_twilio_signature(url, blk_params, cfg.twilio_auth_token)
    assert client.post("/webhooks/twilio/sms", content=urlencode(blk_params), headers={"X-Twilio-Signature": blk_sig}).status_code == 200
    assert any(a.action == "webhook.twilio_sms.blocked" for a in store.list_audit_events())

    # Oversized body via Content-Length pre-check -> 413
    assert client.post("/webhooks/twilio/sms", content=b"x", headers={"Content-Length": str(MAX_WEBHOOK_BYTES + 1)}).status_code == 413

    # SMS with explicit job reference and hours parses into draft payload
    parsed_params = {"From": "+14165550199", "Body": "TLP-1042 chimney cap done, 5.5 hrs", "MessageSid": "SM_PARSED"}
    parsed_sig = compute_twilio_signature(url, parsed_params, cfg.twilio_auth_token)
    assert client.post("/webhooks/twilio/sms", content=urlencode(parsed_params), headers={"X-Twilio-Signature": parsed_sig}).status_code == 200
    parsed_audit = next(a for a in store.list_audit_events() if a.details.get("job_reference") == "TLP-1042")
    parsed_draft = store.get_draft(parsed_audit.target_id or "")
    assert parsed_draft is not None
    assert parsed_draft.payload["job_reference"] == "TLP-1042"
    assert parsed_draft.payload["hours_reported"] == 5.5

    # Scoped admin slash commands execute deterministically without hitting crew parser
    admin_store = Store(":memory:")
    admin_cfg = _make_settings(admin_phones="+14165550100")
    admin_client = TestClient(create_app(settings=admin_cfg, store=admin_store))
    cmd_params = {
        "From": "+14165550100",
        "Body": "/user add +14165550177 Elena Vance elena@tlp.ca crew",
        "MessageSid": "SM_ADMIN_1",
    }
    cmd_sig = compute_twilio_signature(url, cmd_params, admin_cfg.twilio_auth_token)
    assert admin_client.post("/webhooks/twilio/sms", content=urlencode(cmd_params), headers={"X-Twilio-Signature": cmd_sig}).status_code == 200
    added_worker = admin_store.get_active_worker("+14165550177")
    assert added_worker is not None and added_worker.email == "elena@tlp.ca"

    # Invalid phone in admin command returns 200 TwiML (never HTTP 500)
    bad_cmd = {"From": "+14165550100", "Body": "/user add abc Bob Smith", "MessageSid": "SM_ADMIN_BAD"}
    bad_sig = compute_twilio_signature(url, bad_cmd, admin_cfg.twilio_auth_token)
    assert admin_client.post("/webhooks/twilio/sms", content=urlencode(bad_cmd), headers={"X-Twilio-Signature": bad_sig}).status_code == 200


def test_openai_sip_webhook_typed_event_retry_after_error_blocklist_and_crew_line() -> None:
    cfg = _make_settings()
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    store.block_number("+14165550666", reason="robocall")
    observed: list[tuple[str, str, bool]] = []

    async def _fake_observer(call_id: str, _ctx: TLPToolContext, caller_phone: str, is_crew: bool) -> None:
        observed.append((call_id, caller_phone, is_crew))

    valid_headers = {
        "webhook-id": "wh_1",
        "webhook-timestamp": "1700000000",
        "webhook-signature": "v1,sig",
    }

    # Missing webhook secret -> 503 audited
    no_secret_store = Store(":memory:")
    no_secret_client = TestClient(create_app(settings=_make_settings(openai_webhook_secret=""), store=no_secret_store))
    assert no_secret_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers).status_code == 503
    assert any(a.action == "webhook.openai_sip.misconfigured" for a in no_secret_store.list_audit_events())

    # Transient accept error -> 502 first, then retry succeeds (proves no premature dedupe)
    retry_event = _make_sip_event(call_id="rtc_retry_1")
    retry_openai = _FakeOpenAIClient(event=retry_event, accept_mode="error_once")
    client = TestClient(
        create_app(
            settings=cfg,
            store=store,
            openai_client=retry_openai,  # type: ignore[arg-type]
            call_registry=CallRegistry(),
            observer=_fake_observer,
        )
    )
    assert client.post("/webhooks/openai/sip", content=b"{}").status_code == 400
    assert client.post("/webhooks/openai/sip", content=b"{}", headers={**valid_headers, "Content-Length": str(MAX_WEBHOOK_BYTES + 1)}).status_code == 413

    r_err = client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_err.status_code == 502
    assert store.has_intake_event("openai_sip", "rtc_retry_1") is False

    r_ok = client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "accepted"
    assert observed == [("rtc_retry_1", "+14165550123", False)]

    # Duplicate delivery after accept -> deduplicated
    r_dup = client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_dup.status_code == 200
    assert r_dup.json()["status"] == "duplicate"

    # Blocked caller -> rejected via SIP reject
    blk_openai = _FakeOpenAIClient(event=_make_sip_event(call_id="rtc_blk_1", from_uri="<sip:+14165550666@pstn.twilio.com>"))
    blk_client = TestClient(create_app(settings=cfg, store=store, openai_client=blk_openai, observer=_fake_observer))  # type: ignore[arg-type]
    r_blk = blk_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_blk.status_code == 200
    assert r_blk.json()["status"] == "rejected"
    assert blk_openai.calls_api.reject_calls == [("rtc_blk_1", 603)]

    # Crew line unknown caller -> rejected
    crew_unknown_openai = _FakeOpenAIClient(
        event=_make_sip_event(
            call_id="rtc_crew_unauth",
            from_uri="<sip:+14165558888@pstn.twilio.com>",
            to_uri="<sip:+14165550999@sip.api.openai.com>",
        )
    )
    crew_unknown_client = TestClient(create_app(settings=cfg, store=store, openai_client=crew_unknown_openai, observer=_fake_observer))  # type: ignore[arg-type]
    r_cu = crew_unknown_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_cu.status_code == 200
    assert r_cu.json()["status"] == "rejected"
    assert crew_unknown_openai.calls_api.reject_calls == [("rtc_crew_unauth", 603)]

    # Crew line allowlisted worker -> accepted with crew_line=True
    crew_ok_openai = _FakeOpenAIClient(
        event=_make_sip_event(
            call_id="rtc_crew_ok",
            from_uri="<sip:+14165550199@pstn.twilio.com>",
            to_uri="<sip:+14165550999@sip.api.openai.com>",
        )
    )
    crew_ok_client = TestClient(create_app(settings=cfg, store=store, openai_client=crew_ok_openai, observer=_fake_observer))  # type: ignore[arg-type]
    r_cok = crew_ok_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r_cok.status_code == 200
    assert r_cok.json()["status"] == "accepted"
    assert ("rtc_crew_ok", "+14165550199", True) in observed

    # Invalid signature -> 401
    bad_sig_client = TestClient(create_app(settings=cfg, store=Store(":memory:"), openai_client=_FakeOpenAIClient(fail_signature=True)))  # type: ignore[arg-type]
    assert bad_sig_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers).status_code == 401

    # 404 stale call on accept -> 200 no-op
    stale_client = TestClient(create_app(settings=cfg, store=Store(":memory:"), openai_client=_FakeOpenAIClient(event=_make_sip_event("rtc_404"), accept_mode="404")))  # type: ignore[arg-type]
    r404 = stale_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers)
    assert r404.status_code == 200
    assert r404.json()["status"] == "stale_call_ignored"

    # Non-allowlisted caller on crew line when reject_call raises upstream 5xx propagates cleanly
    class _FailingRejectCallsAPI(_FakeCallsAPI):
        async def reject(self, call_id: str, *, status_code: int = 603) -> None:
            del call_id, status_code
            raise RuntimeError("reject upstream 500")

    fail_reject_client = _FakeOpenAIClient(
        event=_make_sip_event(
            call_id="rtc_reject_500",
            from_uri="<sip:+14165550666@pstn.twilio.com>",
        )
    )
    fail_reject_client.calls_api = _FailingRejectCallsAPI()
    fail_reject_client.realtime = _FakeRealtimeNamespace(fail_reject_client.calls_api)
    fr_test_client = TestClient(
        create_app(settings=cfg, store=store, openai_client=fail_reject_client),  # type: ignore[arg-type]
        raise_server_exceptions=False,
    )
    assert fr_test_client.post("/webhooks/openai/sip", content=b"{}", headers=valid_headers).status_code == 500


def test_oauth_callback_code_exchange_and_unconfigured_fallback() -> None:
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "access_token": "super-secret-access-token",
                "refresh_token": "super-secret-refresh-token",
                "expires_in": 3600,
            },
        )

    transport = httpx.MockTransport(handler)

    # Unconfigured credentials -> clean fallback with exchanged=False and zero HTTP calls
    unconfigured_store = SurrealStore("mem://")
    try:
        unconfigured_client = TestClient(
            create_app(
                settings=_make_settings(),
                store=unconfigured_store,
                oauth_http_client=transport,
            )
        )
        for provider in ("jobber", "qbo", "gmail"):
            state = sign_oauth_state(provider, "oauth-secret-123")
            resp = unconfigured_client.get(
                f"/oauth/{provider}/callback",
                params={"code": "auth-code", "state": state},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["provider"] == provider
            assert body["exchanged"] is False
        assert http_calls == []
    finally:
        unconfigured_store.close()

    # Configured credentials -> exchanges code, stores SurrealStore token metadata, audits without leaking secrets
    configured_store = SurrealStore("mem://")
    try:
        cfg = _make_settings(
            qbo_client_id="qbo-cid",
            qbo_client_secret="qbo-csec",
            jobber_client_id="jobber-cid",
            jobber_client_secret="jobber-csec",
            google_client_id="gmail-cid",
            google_client_secret="gmail-csec",
        )
        configured_client = TestClient(
            create_app(
                settings=cfg,
                store=configured_store,
                oauth_http_client=transport,
            )
        )

        qbo_resp = configured_client.get(
            "/oauth/qbo/callback",
            params={
                "code": "qbo-code",
                "state": sign_oauth_state("qbo", cfg.oauth_state_secret),
                "realmId": "934145000099",
            },
        )
        assert qbo_resp.status_code == 200
        qbo_body = qbo_resp.json()
        assert qbo_body["exchanged"] is True
        assert qbo_body["provider"] == "qbo"
        assert qbo_body["realm_id"] == "934145000099"
        assert qbo_body["expires_in"] == 3600
        assert "super-secret-access-token" not in qbo_resp.text

        jobber_resp = configured_client.get(
            "/oauth/jobber/callback",
            params={
                "code": "jobber-code",
                "state": sign_oauth_state("jobber", cfg.oauth_state_secret),
            },
        )
        assert jobber_resp.status_code == 200
        assert jobber_resp.json()["exchanged"] is True

        gmail_resp = configured_client.get(
            "/oauth/gmail/callback",
            params={
                "code": "gmail-code",
                "state": sign_oauth_state("gmail", cfg.oauth_state_secret),
            },
        )
        assert gmail_resp.status_code == 200
        assert gmail_resp.json()["exchanged"] is True

        assert len(http_calls) == 3
        audit_actions = {a["action"] for a in configured_store.list_audit_events()}
        assert "oauth.qbo.token_exchanged" in audit_actions
        assert "oauth.jobber.token_exchanged" in audit_actions
        assert "oauth.gmail.token_exchanged" in audit_actions

        for provider in ("qbo", "jobber", "gmail"):
            res = configured_store._db.query(
                'SELECT * FROM type::record("qbo_oauth_tokens", $k);',
                {"k": provider},
            ).execute()
            rows = res[0] if isinstance(res, list) and res and isinstance(res[0], list) else res
            assert isinstance(rows, list) and len(rows) == 1
            assert rows[0]["provider"] == provider
    finally:
        configured_store.close()


def test_office_draft_decision_invokes_on_draft_approved_only_on_approval() -> None:
    store = SurrealStore("mem://")
    approved_drafts: list[dict[str, Any]] = []

    async def _on_approved(draft: dict[str, Any]) -> None:
        approved_drafts.append(draft)

    try:
        cfg = _make_settings(office_tokens="barbara:office-secret-tok")
        client = TestClient(
            create_app(
                settings=cfg,
                store=store,
                on_draft_approved=_on_approved,
            )
        )
        headers = {"X-TLP-Office-Token": "office-secret-tok"}

        draft_reject = store.create_draft(
            draft_type="crew_update",
            payload={"summary": "Reject me", "hours_reported": 2.0},
            created_by_phone="+14165550199",
        )
        draft_approve = store.create_draft(
            draft_type="crew_update",
            payload={"summary": "Approve me", "hours_reported": 4.5},
            created_by_phone="+14165550199",
        )

        rej_resp = client.post(
            f"/office/drafts/{draft_reject['draft_id']}/decision",
            headers=headers,
            json={
                "expected_content_hash": draft_reject["content_hash"],
                "new_state": "rejected",
                "reason": "duplicate",
            },
        )
        assert rej_resp.status_code == 200
        assert rej_resp.json()["draft"]["state"] == "rejected"
        assert approved_drafts == []
        assert not any(
            a["action"] == "office.draft.dispatch_ready" and a["target_id"] == draft_reject["draft_id"]
            for a in store.list_audit_events()
        )

        app_resp = client.post(
            f"/office/drafts/{draft_approve['draft_id']}/decision",
            headers=headers,
            json={
                "expected_content_hash": draft_approve["content_hash"],
                "new_state": "approved",
                "reason": "verified",
            },
        )
        assert app_resp.status_code == 200
        assert app_resp.json()["draft"]["state"] == "approved"
        assert len(approved_drafts) == 1
        assert approved_drafts[0]["draft_id"] == draft_approve["draft_id"]
        assert approved_drafts[0]["state"] == "approved"
        assert any(
            a["action"] == "office.draft.dispatch_ready"
            and a["target_id"] == draft_approve["draft_id"]
            and a["actor"] == "barbara"
            and a["details"]["hook_configured"] is True
            for a in store.list_audit_events()
        )
    finally:
        store.close()
