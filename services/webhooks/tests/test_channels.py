from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient
from tlp_core.models import JobRecordModel
from tlp_core.office import Office
from tlp_core.security import compute_twilio_signature
from tlp_core.surreal_store import SurrealStore
from tlp_webhooks.app import create_app
from tlp_webhooks.channels import READ_ONLY, GmailOAuth, deliver_rcs, stage_gmail
from tlp_webhooks.settings import WebhookSettings


def test_gmail_one_time():
    db = SurrealStore()
    vault = AsyncMock()

    def exchange(request):
        assert request.url.host == "oauth2.googleapis.com"
        return httpx.Response(200, json={"access_token": "private", "scope": READ_ONLY})

    gmail = GmailOAuth(
        "client",
        "secret",
        "https://example.org/oauth/gmail/callback",
        "test-state",
        httpx.AsyncClient(transport=httpx.MockTransport(exchange)),
        vault,
    )
    client = TestClient(create_app(store=db, gmail=gmail, settings=WebhookSettings()))
    state = parse_qs(urlparse(gmail.authorization_url()).query)["state"][0]

    def complete(value):
        return client.get("/oauth/gmail/callback", params={"state": value, "code": "secret-code"})

    assert complete("wrong").status_code == 400
    response = complete(state)
    assert response.status_code == 200 and "private" not in response.text
    assert complete(state).status_code == 409
    vault.assert_awaited_once()
    assert "private" not in str(db.list_audit_events())
    assert stage_gmail(db, "msg", "hello") == stage_gmail(db, "msg", "hello")
    db.close()


async def test_rcs_inbound_and_outbound():
    db = SurrealStore()
    actor, phone = "+14165550111", "+14165550112"
    db.upsert_worker(actor, "Test", role="office")
    db.upsert_job(JobRecordModel(job_number="A", customer_phone_e164=phone))
    cfg = WebhookSettings(rcs_sender="rcs:brand", twilio_auth_token="test")
    client = TestClient(create_app(store=db, settings=cfg))
    path = "/webhooks/twilio/rcs"
    data = {"MessageSid": "SM1", "From": "rcs:" + phone, "To": "rcs:brand", "Body": "/block 123"}
    assert client.post(path, data=data).status_code == 401
    sig = compute_twilio_signature(cfg.public_base_url + path, data, "test")
    for _ in range(2):
        assert client.post(path, data=data, headers={"X-Twilio-Signature": sig}).status_code == 200
    assert len(db.drafts_of_type("inbox")) == 1
    draft = Office(db, actor).contact("A", "rcs_message", "Visit", "ref")
    send = AsyncMock(return_value="SM2")
    db.transition_draft(
        draft["draft_id"], expected_content_hash=draft["content_hash"], actor=actor, new_state="approved"
    )

    async def deliver(consent):
        return await deliver_rcs(
            db,
            draft["draft_id"],
            draft["content_hash"],
            service_sid="MG1",
            consent_check=lambda *_: consent,
            send=send,
        )

    with pytest.raises(PermissionError):
        await deliver(False)
    assert await deliver(True) == "SM2"
    with pytest.raises(PermissionError):
        await deliver(True)
    send.assert_awaited_once_with(To="rcs:" + phone, Body="Visit", MessagingServiceSid="MG1")
    db.close()


async def test_provider_timeout_requires_reconciliation():
    db = SurrealStore()
    actor, phone = "+14165550111", "+14165550112"
    db.upsert_worker(actor, "Test", role="billing")
    db.upsert_job(JobRecordModel(job_number="A", customer_phone_e164=phone))
    draft = Office(db, actor).contact("A", "rcs_message", "Visit", "ref")
    db.transition_draft(
        draft["draft_id"], expected_content_hash=draft["content_hash"], actor=actor, new_state="approved"
    )
    send = AsyncMock(side_effect=TimeoutError())

    async def deliver():
        await deliver_rcs(
            db,
            draft["draft_id"],
            draft["content_hash"],
            service_sid="MG1",
            consent_check=lambda *_: True,
            send=send,
        )

    with pytest.raises(TimeoutError):
        await deliver()
    assert db.get_draft(draft["draft_id"])["state"] == "failed_retryable"
    with pytest.raises(PermissionError):
        await deliver()
    send.assert_awaited_once()
    db.close()
