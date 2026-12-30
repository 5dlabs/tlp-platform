"""Always-on FastAPI webhook and OAuth callback service for Three Little Pigs Masonry."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import parse_qsl

from fastapi import FastAPI, HTTPException, Request, Response
from openai import AsyncOpenAI, InvalidWebhookSignatureError

from tlp_core.models import IntakeEvent
from tlp_core.security import (
    MAX_WEBHOOK_BYTES,
    PayloadTooLargeError,
    check_raw_body_size,
    normalize_phone_e164,
    verify_oauth_state,
    verify_twilio_signature,
)
from tlp_core.store import Store
from tlp_core.tools import TLPToolContext, log_crew_update_draft
from tlp_openai_sip.agent import (
    CallRegistry,
    accept_call,
    build_accept_payload,
    caller_phone_from_sip_headers,
    observe_call,
)
from tlp_webhooks.settings import WebhookSettings

REQUIRED_OPENAI_WEBHOOK_HEADERS = ("webhook-id", "webhook-timestamp", "webhook-signature")
EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response></Response>'

ObserverFn = Callable[[str, TLPToolContext, str], Awaitable[None]]


def _extract_event_fields(event: Any) -> tuple[str, str, Any]:
    if isinstance(event, dict):
        event_type = str(event.get("type", ""))
        data = event.get("data") or {}
        call_id = str(data.get("call_id", ""))
        sip_headers = data.get("sip_headers")
        return event_type, call_id, sip_headers

    event_type = str(getattr(event, "type", ""))
    data = getattr(event, "data", None)
    call_id = str(getattr(data, "call_id", "")) if data is not None else ""
    sip_headers = getattr(data, "sip_headers", None) if data is not None else None
    return event_type, call_id, sip_headers


def create_app(
    *,
    settings: WebhookSettings | None = None,
    store: Store | None = None,
    openai_client: AsyncOpenAI | None = None,
    call_registry: CallRegistry | None = None,
    observer: ObserverFn | None = None,
) -> FastAPI:
    cfg = settings or WebhookSettings.from_env()
    active_store = store or Store(cfg.db_path)
    tool_ctx = TLPToolContext(
        store=active_store,
        office_transfer_target=cfg.office_transfer_target,
    )
    registry = call_registry or CallRegistry()
    active_observer: ObserverFn = observer or (
        lambda cid, ctx, phone: observe_call(cid, ctx, phone)
    )

    def _get_openai_client() -> AsyncOpenAI:
        nonlocal openai_client
        if openai_client is None:
            openai_client = AsyncOpenAI(
                api_key=cfg.openai_api_key or "unset",
                webhook_secret=cfg.openai_webhook_secret or None,
            )
        return openai_client

    fastapi_app = FastAPI(title="tlp-webhooks", version="0.1.0")
    fastapi_app.state.store = active_store
    fastapi_app.state.tool_ctx = tool_ctx
    fastapi_app.state.call_registry = registry

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "tlp-webhooks"}

    def _handle_oauth_callback(provider: str, code: str | None, state: str | None) -> dict[str, Any]:
        if not code:
            raise HTTPException(status_code=400, detail="Missing OAuth authorization code")
        if not verify_oauth_state(state, provider, cfg.oauth_state_secret):
            active_store.append_audit(
                actor="oauth_callback",
                action=f"oauth.{provider}.invalid_state",
                target_id=None,
                details={"provider": provider},
            )
            raise HTTPException(status_code=400, detail="Invalid or expired OAuth state")
        active_store.append_audit(
            actor="oauth_callback",
            action=f"oauth.{provider}.callback_verified",
            target_id=None,
            details={"provider": provider, "code_present": True},
        )
        return {
            "status": "verified",
            "provider": provider,
            "message": "OAuth state verified; token exchange remains gated until approved.",
        }

    @fastapi_app.get("/oauth/jobber/callback")
    async def jobber_oauth_callback(code: str | None = None, state: str | None = None) -> dict[str, Any]:
        return _handle_oauth_callback("jobber", code, state)

    @fastapi_app.get("/oauth/qbo/callback")
    async def qbo_oauth_callback(code: str | None = None, state: str | None = None) -> dict[str, Any]:
        return _handle_oauth_callback("qbo", code, state)

    @fastapi_app.post("/webhooks/twilio/sms")
    async def twilio_sms_webhook(request: Request) -> Response:
        raw_body = await request.body()
        try:
            check_raw_body_size(raw_body, MAX_WEBHOOK_BYTES)
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        params = dict(parse_qsl(raw_body.decode("utf-8", errors="replace"), keep_blank_values=True))
        expected_url = f"{cfg.public_base_url.rstrip('/')}/webhooks/twilio/sms"
        signature = request.headers.get("X-Twilio-Signature")
        if not verify_twilio_signature(expected_url, params, signature, cfg.twilio_auth_token):
            active_store.append_audit(
                actor="twilio_sms",
                action="webhook.twilio_sms.invalid_signature",
                target_id=params.get("MessageSid"),
                details={},
            )
            raise HTTPException(status_code=401, detail="Invalid Twilio webhook signature")

        from_phone = normalize_phone_e164(params.get("From", ""))
        message_sid = params.get("MessageSid", "").strip() or "missing-sid"
        body_text = params.get("Body", "").strip()

        _, is_dup = active_store.record_intake_event(
            IntakeEvent(
                source="twilio_sms",
                external_id=message_sid,
                caller_phone=from_phone,
                payload={"Body": body_text, "From": from_phone, "MessageSid": message_sid},
            )
        )
        if is_dup:
            return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)

        worker = active_store.get_active_worker(from_phone)
        if worker is None:
            active_store.append_audit(
                actor=from_phone or "unknown",
                action="webhook.twilio_sms.ignored_unknown_number",
                target_id=message_sid,
                details={},
            )
            return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)

        if body_text:
            log_crew_update_draft(
                tool_ctx,
                worker_phone=from_phone,
                job_reference="SMS-UNASSIGNED",
                summary=body_text[:1000],
            )
        return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)

    @fastapi_app.post("/webhooks/openai/sip")
    async def openai_sip_webhook(request: Request) -> dict[str, Any]:
        raw_body = await request.body()
        try:
            check_raw_body_size(raw_body, MAX_WEBHOOK_BYTES)
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        missing_headers = [h for h in REQUIRED_OPENAI_WEBHOOK_HEADERS if h not in request.headers]
        if missing_headers:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required webhook headers: {', '.join(missing_headers)}",
            )

        client = _get_openai_client()
        try:
            event = client.webhooks.unwrap(bytes(raw_body), request.headers)
        except InvalidWebhookSignatureError as exc:
            active_store.append_audit(
                actor="openai_sip",
                action="webhook.openai_sip.invalid_signature",
                target_id=None,
                details={},
            )
            raise HTTPException(status_code=401, detail="Invalid OpenAI webhook signature") from exc

        event_type, call_id, sip_headers = _extract_event_fields(event)
        if event_type != "realtime.call.incoming":
            return {"status": "ignored", "event_type": event_type}

        if not call_id:
            raise HTTPException(status_code=400, detail="Missing call_id in incoming call event")

        caller_phone = caller_phone_from_sip_headers(sip_headers)
        _, is_dup = active_store.record_intake_event(
            IntakeEvent(
                source="openai_sip",
                external_id=call_id,
                caller_phone=caller_phone,
                payload={"call_id": call_id, "event_type": event_type},
            )
        )
        if is_dup or registry.is_active(call_id):
            return {"status": "duplicate", "call_id": call_id}

        payload = await build_accept_payload(tool_ctx, caller_phone)
        accepted = await accept_call(client, call_id, payload)
        if not accepted:
            return {"status": "stale_call_ignored", "call_id": call_id}

        started = registry.register(
            call_id,
            lambda: active_observer(call_id, tool_ctx, caller_phone),
        )
        await asyncio.sleep(0)
        return {"status": "accepted" if started else "duplicate", "call_id": call_id}

    return fastapi_app


app = create_app()
