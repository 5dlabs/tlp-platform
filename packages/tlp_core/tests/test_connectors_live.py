"""Offline MockTransport tests for live httpx connectors and safe media archiving."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from tlp_core.connectors import (
    GmailConnector,
    JobberGraphQLClient,
    QboCanadaClient,
    TwilioRcsClient,
)
from tlp_core.media_archive import save_media_bytes
from tlp_core.surreal_store import SurrealStore


# ---------------------------------------------------------------------------
# TwilioRcsClient
# ---------------------------------------------------------------------------


async def test_twilio_send_message_basic_auth_and_media_urls() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = parse_qs(request.content.decode("utf-8"))
        return httpx.Response(201, json={"sid": "SM123", "status": "queued"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        rcs = TwilioRcsClient(
            account_sid="AC_TEST_123",
            auth_token="tok_test_456",
            messaging_service_sid="MG_SVC_789",
        )
        res = await rcs.send_message(
            to_phone="+14165550182",
            body="Crew arrives at 09:00",
            media_urls=["https://cdn.example.com/1.jpg", "https://cdn.example.com/2.jpg"],
            client=client,
        )
        assert res["sid"] == "SM123"
        assert captured["method"] == "POST"
        assert captured["url"] == "https://api.twilio.com/2010-04-01/Accounts/AC_TEST_123/Messages.json"
        expected_auth = "Basic " + base64.b64encode(b"AC_TEST_123:tok_test_456").decode("ascii")
        assert captured["auth"] == expected_auth
        body = captured["body"]
        assert isinstance(body, dict)
        assert body["To"] == ["+14165550182"]
        assert body["Body"] == ["Crew arrives at 09:00"]
        assert body["MessagingServiceSid"] == ["MG_SVC_789"]
        assert body["MediaUrl"] == [
            "https://cdn.example.com/1.jpg",
            "https://cdn.example.com/2.jpg",
        ]
    finally:
        await client.aclose()


async def test_twilio_send_message_falls_back_to_rcs_sender_id() -> None:
    captured_body: dict[str, list[str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(parse_qs(request.content.decode("utf-8")))
        return httpx.Response(201, json={"sid": "SM999", "status": "queued"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rcs = TwilioRcsClient(account_sid="AC1", auth_token="tok", rcs_sender_id="tlp_rcs")
        res = await rcs.send_message("+14165550182", "Hello", client=client)
        assert res["sid"] == "SM999"
        assert captured_body["From"] == ["tlp_rcs"]


async def test_twilio_fetch_media_bytes_streaming_and_size_cap() -> None:
    payload = b"\xff\xd8\xff\xe0" + (b"masonry-photo" * 100)
    expected_sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oversized-header"):
            return httpx.Response(
                200,
                content=b"abc",
                headers={"Content-Type": "image/jpeg", "Content-Length": "999999"},
            )
        if request.url.path.endswith("/oversized-stream"):
            return httpx.Response(200, content=b"x" * 2048, headers={"Content-Type": "image/png"})
        return httpx.Response(
            200,
            content=payload,
            headers={"Content-Type": "image/jpeg; charset=binary"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rcs = TwilioRcsClient(account_sid="AC1", auth_token="tok", messaging_service_sid="MG1")

        data, content_type, sha256_hex = await rcs.fetch_media_bytes(
            "https://api.twilio.com/2010-04-01/Accounts/AC1/Messages/MM1/Media/ME1",
            max_bytes=4096,
            client=client,
        )
        assert data == payload
        assert content_type == "image/jpeg"
        assert sha256_hex == expected_sha

        with pytest.raises(ValueError, match="max_bytes"):
            await rcs.fetch_media_bytes(
                "https://api.twilio.com/oversized-header",
                max_bytes=1024,
                client=client,
            )

        with pytest.raises(ValueError, match="max_bytes"):
            await rcs.fetch_media_bytes(
                "https://api.twilio.com/oversized-stream",
                max_bytes=1024,
                client=client,
            )

        with pytest.raises(ValueError, match="https://"):
            await rcs.fetch_media_bytes("http://insecure.example.com/photo.jpg", client=client)


# ---------------------------------------------------------------------------
# QboCanadaClient
# ---------------------------------------------------------------------------


async def test_qbo_oauth_exchange_and_single_flight_refresh() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode("utf-8"))
        grant = form["grant_type"][0]
        calls.append({"grant_type": grant, "url": str(request.url)})
        if grant == "authorization_code":
            return httpx.Response(
                200,
                json={"access_token": "qbo_acc_1", "refresh_token": "qbo_ref_1", "expires_in": 3600},
            )
        return httpx.Response(
            200,
            json={"access_token": "qbo_acc_2", "refresh_token": "qbo_ref_2", "expires_in": 3600},
        )

    store = SurrealStore("mem://")
    try:
        qbo = QboCanadaClient(store, realm_id="934145000001", monthly_limit=100)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tok = await qbo.exchange_oauth_code(
                code="auth_code_1",
                redirect_uri="https://app.tlp.ca/oauth/qbo/callback",
                client_id="cid",
                client_secret="csec",
                client=client,
            )
            assert tok["access_token"] == "qbo_acc_1"
            assert qbo.refresh_token == "qbo_ref_1"

            # Simulate another worker holding the single-flight refresh lock
            assert store.acquire_refresh_lock("qbo", "other-worker", ttl_seconds=60) is True
            with pytest.raises(RuntimeError, match="single-flight"):
                await qbo.refresh_tokens_single_flight("cid", "csec", client=client)
            assert store.release_refresh_lock("qbo", "other-worker") is True

            # Once released, single-flight refresh succeeds and releases lock afterward
            refreshed = await qbo.refresh_tokens_single_flight("cid", "csec", client=client)
            assert refreshed["access_token"] == "qbo_acc_2"
            assert qbo.refresh_token == "qbo_ref_2"
            assert store.acquire_refresh_lock("qbo", "verify-released", ttl_seconds=10) is True
            assert len(calls) == 2
    finally:
        store.close()


async def test_qbo_query_invoices_and_create_bill_draft_quota_gating() -> None:
    network_hits = 0
    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal network_hits
        network_hits += 1
        seen_requests.append((request.method, str(request.url), dict(request.url.params)))
        if request.method == "GET":
            return httpx.Response(200, json={"QueryResponse": {"Invoice": [{"Id": "101", "Balance": 450.0}]}})
        return httpx.Response(200, json={"Bill": {"Id": "B-55", "TotalAmt": 320.5}})

    store = SurrealStore("mem://")
    try:
        qbo = QboCanadaClient(store, realm_id="123456789", monthly_limit=100)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            # Normal quota -> read & approved_write both succeed and record usage
            inv = await qbo.query_invoices("acc_tok", "2026-12", client=client)
            assert inv["QueryResponse"]["Invoice"][0]["Id"] == "101"
            assert store.get_quota_status("2026-12", monthly_limit=100).coreplus_calls == 1

            bill = await qbo.create_bill_draft(
                "acc_tok",
                "2026-12",
                {"VendorRef": {"value": "56"}, "Line": [{"Amount": 320.5}]},
                request_id="req-idemp-001",
                client=client,
            )
            assert bill["Bill"]["Id"] == "B-55"
            assert store.get_quota_status("2026-12", monthly_limit=100).coreplus_calls == 2
            assert seen_requests[1][2]["requestid"] == "req-idemp-001"

            # Push quota to 95% (reserve_approved_writes_only): read blocked, approved_write allowed
            store.record_api_call("2026-12", "coreplus", 93)
            assert store.get_quota_status("2026-12", monthly_limit=100).mode == "reserve_approved_writes_only"
            hits_before = network_hits
            with pytest.raises(RuntimeError, match="reserve_approved_writes_only"):
                await qbo.query_invoices("acc_tok", "2026-12", client=client)
            assert network_hits == hits_before  # Strictly blocked before any HTTP call

            bill2 = await qbo.create_bill_draft(
                "acc_tok",
                "2026-12",
                {"VendorRef": {"value": "56"}, "Line": [{"Amount": 100.0}]},
                request_id="req-idemp-002",
                client=client,
            )
            assert bill2["Bill"]["Id"] == "B-55"

            # Push quota to 100% (hard_stop): both read and approved_write strictly blocked
            store.record_api_call("2026-12", "coreplus", 4)
            assert store.get_quota_status("2026-12", monthly_limit=100).mode == "hard_stop"
            hits_before_stop = network_hits
            with pytest.raises(RuntimeError, match="hard_stop"):
                await qbo.create_bill_draft(
                    "acc_tok",
                    "2026-12",
                    {"VendorRef": {"value": "56"}},
                    request_id="req-idemp-003",
                    client=client,
                )
            assert network_hits == hits_before_stop
    finally:
        store.close()


# ---------------------------------------------------------------------------
# JobberGraphQLClient
# ---------------------------------------------------------------------------


async def test_jobber_oauth_graphql_and_list_active_jobs() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/oauth/token":
            form = parse_qs(request.content.decode("utf-8"))
            assert form["grant_type"] == ["authorization_code"]
            return httpx.Response(200, json={"access_token": "jb_acc", "refresh_token": "jb_ref"})
        assert request.url.path == "/api/graphql"
        assert request.headers["authorization"] == "Bearer jb_acc"
        assert "x-jobber-graphql-version" in request.headers
        body = json.loads(request.content.decode("utf-8"))
        if "badField" in body["query"]:
            return httpx.Response(200, json={"errors": [{"message": "Field not found"}]})
        return httpx.Response(
            200,
            json={
                "data": {
                    "jobs": {
                        "nodes": [
                            {"id": "j1", "jobNumber": "TLP-1042", "title": "Chimney Repointing", "jobStatus": "ACTIVE"}
                        ]
                    }
                }
            },
        )

    jobber = JobberGraphQLClient(client_id="jb_cid", refresh_token="jb_ref")
    assert jobber.timesheets_write_supported is False

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tok = await jobber.exchange_oauth_code(
            code="jb_code",
            redirect_uri="https://app.tlp.ca/oauth/jobber/callback",
            client_secret="jb_sec",
            client=client,
        )
        assert tok["access_token"] == "jb_acc"

        jobs = await jobber.list_active_jobs("jb_acc", client=client)
        assert len(jobs) == 1
        assert jobs[0]["jobNumber"] == "TLP-1042"

        with pytest.raises(RuntimeError, match="Jobber GraphQL errors"):
            await jobber.graphql_query("jb_acc", "query { badField }", client=client)


# ---------------------------------------------------------------------------
# GmailConnector
# ---------------------------------------------------------------------------


async def test_gmail_oauth_list_threads_and_draft_only() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(f"{request.method} {request.url.path}")
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "gm_acc", "refresh_token": "gm_ref"})
        if request.url.path.endswith("/threads"):
            assert request.url.params.get("q") == "invoice"
            return httpx.Response(200, json={"threads": [{"id": "th_1", "snippet": "Overdue invoice"}]})
        if request.url.path.endswith("/drafts"):
            payload = json.loads(request.content.decode("utf-8"))
            raw = base64.urlsafe_b64decode(payload["message"]["raw"]).decode("utf-8")
            assert "To: customer@example.ca" in raw
            assert "Subject: Estimate Follow-up" in raw
            assert "Thank you for contacting Three Little Pigs Masonry." in raw
            return httpx.Response(200, json={"id": "dr_1", "message": {"id": "m_1"}})
        return httpx.Response(404)

    gmail = GmailConnector(client_id="gm_cid", refresh_token="gm_ref")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tok = await gmail.exchange_oauth_code(
            code="gm_code",
            redirect_uri="https://app.tlp.ca/oauth/gmail/callback",
            client_secret="gm_sec",
            client=client,
        )
        assert tok["access_token"] == "gm_acc"

        threads = await gmail.list_recent_threads("gm_acc", query="invoice", max_results=5, client=client)
        assert len(threads) == 1 and threads[0]["id"] == "th_1"

        draft = await gmail.create_gmail_draft(
            "gm_acc",
            to_email="customer@example.ca",
            subject="Estimate Follow-up",
            body="Thank you for contacting Three Little Pigs Masonry.",
            client=client,
        )
        assert draft["id"] == "dr_1"

        # Ensure /messages/send was never called
        assert not any("/send" in p for p in seen_paths)

        # Reject header injection attempts
        with pytest.raises(ValueError, match="CR/LF"):
            await gmail.create_gmail_draft(
                "gm_acc",
                to_email="victim@example.ca\r\nBcc: evil@example.com",
                subject="Hi",
                body="Body",
                client=client,
            )


# ---------------------------------------------------------------------------
# media_archive.save_media_bytes
# ---------------------------------------------------------------------------


def test_media_archive_sanitization_and_sha256_dedup(tmp_path: Path) -> None:
    photo = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    expected_sha = hashlib.sha256(photo).hexdigest()

    # Path traversal attempt in address_key and job_reference is neutralized inside root_dir
    first = save_media_bytes(
        tmp_path,
        photo,
        "image/png; charset=binary",
        address_key="../../etc/passwd",
        job_reference="../TLP-1042/../../evil",
    )
    assert first["sha256"] == expected_sha
    assert first["size_bytes"] == len(photo)
    assert first["deduplicated"] is False
    assert ".." not in first["relative_path"]
    assert first["relative_path"].endswith(f"/{expected_sha}.png")

    saved_file = (tmp_path / first["relative_path"]).resolve()
    assert saved_file.is_relative_to(tmp_path.resolve())
    assert saved_file.read_bytes() == photo

    # Second save of identical bytes (even with different labels) deduplicates idempotently
    second = save_media_bytes(
        tmp_path,
        photo,
        "image/png",
        address_key="418 Oakwood Ave",
        job_reference="TLP-9999",
    )
    assert second["sha256"] == expected_sha
    assert second["size_bytes"] == len(photo)
    assert second["deduplicated"] is True
    assert second["relative_path"] == first["relative_path"]

    # Empty / dot-only labels fall back to safe default segments
    other = save_media_bytes(tmp_path, b"different-content", "application/octet-stream", address_key="..", job_reference="")
    assert other["deduplicated"] is False
    assert other["relative_path"].startswith("unassigned/general/")
    assert other["relative_path"].endswith(".bin")
