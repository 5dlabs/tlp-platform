"""Always-on FastAPI webhook and OAuth callback service for Three Little Pigs Masonry."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import hmac
import json
import secrets
from typing import Any, Literal
from urllib.parse import parse_qsl

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from openai import AsyncOpenAI, InvalidWebhookSignatureError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tlp_core.admin_commands import handle_admin_slash_command
from tlp_core.connectors import TwilioRcsClient
from tlp_core.media_archive import save_media_bytes
from tlp_core.models import IntakeEvent, SmsParsedCrewUpdate
from tlp_core.security import (
    MAX_WEBHOOK_BYTES,
    normalize_phone_e164,
    verify_oauth_state,
    verify_twilio_signature,
)
from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext, log_crew_update_draft
from tlp_openai_sip.agent import (
    CallRegistry,
    accept_call,
    build_accept_payload,
    caller_phone_from_sip_headers,
    observe_call,
    phone_from_sip_uri,
    reject_call,
    sip_header_value,
)
from tlp_openai_sip.multimodal import extract_sms_crew_update
from tlp_webhooks.oauth_exchange import OAuthProvider, exchange_and_store_oauth_code
from tlp_webhooks.settings import WebhookSettings
from tlp_webhooks.web_ui import build_web_ui_router

REQUIRED_OPENAI_WEBHOOK_HEADERS = ("webhook-id", "webhook-timestamp", "webhook-signature")
EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response></Response>'

ObserverFn = Callable[[str, TLPToolContext, str, bool], Awaitable[None]]
SmsParserFn = Callable[[str], SmsParsedCrewUpdate]


class OfficeDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_content_hash: str = Field(min_length=1)
    new_state: Literal["approved", "rejected", "conflict_flagged", "pending_office_review"]
    reason: str = Field(default="", max_length=500)


def _parse_office_tokens(raw: str) -> dict[str, str]:
    """Parse ``actor:token,actor:token`` into ``{token: actor}``, skipping malformed entries."""
    mapping: dict[str, str] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item or ":" not in item:
            continue
        actor, token = item.split(":", 1)
        actor = actor.strip()
        token = token.strip()
        if actor and token:
            mapping[token] = actor
    return mapping


async def _read_capped_body(request: Request, max_bytes: int = MAX_WEBHOOK_BYTES) -> bytes:
    """Enforce max_bytes before full buffering via Content-Length pre-check and streaming cap."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="Webhook payload exceeds limit")
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Webhook payload exceeds limit")
        chunks.append(chunk)
    return b"".join(chunks)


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


def _first_param(pairs: list[tuple[str, str]], key: str) -> str:
    for k, v in pairs:
        if k == key:
            return v
    return ""


def create_app(
    *,
    settings: WebhookSettings | None = None,
    store: Store | SurrealStore | None = None,
    openai_client: AsyncOpenAI | None = None,
    call_registry: CallRegistry | None = None,
    observer: ObserverFn | None = None,
    sms_parser: SmsParserFn | None = None,
    on_draft_approved: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    oauth_http_client: Any = None,
) -> FastAPI:
    cfg = settings or WebhookSettings.from_env()
    owns_store = store is None
    if store is not None:
        active_store: Store | SurrealStore = store
    elif cfg.surreal_url:
        active_store = SurrealStore(cfg.surreal_url)
    else:
        active_store = Store(cfg.db_path)
    if cfg.seed_file:
        active_store.seed_from_file(cfg.seed_file)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_store:
                active_store.close()

    admin_phones = {
        normalize_phone_e164(p)
        for p in cfg.admin_phones.split(",")
        if normalize_phone_e164(p)
    }

    tool_ctx = TLPToolContext(
        store=active_store,
        office_transfer_target=cfg.office_transfer_target,
    )
    registry = call_registry or CallRegistry()
    active_sms_parser: SmsParserFn = sms_parser or extract_sms_crew_update
    pending_calls: set[str] = set()
    crew_number_e164 = normalize_phone_e164(cfg.crew_phone_number) if cfg.crew_phone_number else ""

    def _get_openai_client() -> AsyncOpenAI:
        nonlocal openai_client
        if openai_client is None:
            openai_client = AsyncOpenAI(
                api_key=cfg.openai_api_key or "unset",
                webhook_secret=cfg.openai_webhook_secret or None,
            )
        return openai_client

    active_observer: ObserverFn = observer or (
        lambda cid, ctx, phone, is_crew: observe_call(
            cid,
            ctx,
            phone,
            crew_line=is_crew,
            openai_client=_get_openai_client(),
        )
    )

    fastapi_app = FastAPI(title="tlp-webhooks", version="0.1.0", lifespan=_lifespan)
    fastapi_app.state.store = active_store
    fastapi_app.state.tool_ctx = tool_ctx
    fastapi_app.state.call_registry = registry

    allowed_sso_emails = frozenset(
        e.strip().lower() for e in cfg.allowed_sso_emails.split(",") if e.strip()
    )
    session_secret = cfg.session_secret or cfg.oauth_state_secret or secrets.token_hex(32)
    fastapi_app.include_router(
        build_web_ui_router(
            active_store,
            tool_ctx,
            session_secret=session_secret,
            google_client_id=cfg.google_client_id,
            google_client_secret=cfg.google_client_secret,
            public_base_url=cfg.public_base_url,
            allowed_domain=cfg.allowed_sso_domain,
            allowed_emails=allowed_sso_emails,
            allow_dev_login=cfg.allow_dev_login,
        )
    )

    @fastapi_app.get("/")
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/app/", status_code=302)

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "tlp-webhooks"}

    def _oauth_credentials_for(provider: OAuthProvider) -> tuple[str, str]:
        if provider == "qbo":
            return cfg.qbo_client_id, cfg.qbo_client_secret
        if provider == "jobber":
            return cfg.jobber_client_id, cfg.jobber_client_secret
        return cfg.google_client_id, cfg.google_client_secret

    async def _handle_oauth_callback(
        provider: OAuthProvider,
        code: str | None,
        state: str | None,
        *,
        realm_id: str = "",
    ) -> dict[str, Any]:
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
            target_id=realm_id or None,
            details={"provider": provider, "code_present": True},
        )
        client_id, client_secret = _oauth_credentials_for(provider)
        redirect_uri = f"{cfg.public_base_url.rstrip('/')}/oauth/{provider}/callback"
        try:
            if isinstance(oauth_http_client, httpx.AsyncBaseTransport):
                async with httpx.AsyncClient(transport=oauth_http_client) as transport_client:
                    exchange_result = await exchange_and_store_oauth_code(
                        provider,
                        code=code,
                        redirect_uri=redirect_uri,
                        store=active_store,
                        client_id=client_id,
                        client_secret=client_secret,
                        realm_id=realm_id,
                        http_client=transport_client,
                    )
            else:
                exchange_result = await exchange_and_store_oauth_code(
                    provider,
                    code=code,
                    redirect_uri=redirect_uri,
                    store=active_store,
                    client_id=client_id,
                    client_secret=client_secret,
                    realm_id=realm_id,
                    http_client=oauth_http_client,
                )
        except httpx.HTTPError as exc:
            active_store.append_audit(
                actor="oauth_callback",
                action=f"oauth.{provider}.exchange_failed",
                target_id=realm_id or None,
                details={"provider": provider, "error": type(exc).__name__},
            )
            raise HTTPException(status_code=502, detail="OAuth token exchange failed") from exc

        if exchange_result.get("exchanged"):
            return {
                "status": "exchanged",
                "provider": provider,
                "exchanged": True,
                "realm_id": exchange_result.get("realm_id", realm_id),
                "expires_in": exchange_result.get("expires_in"),
            }
        return {
            "status": "verified",
            "provider": provider,
            "exchanged": False,
            "reason": exchange_result.get("reason", "credentials_not_configured"),
            "message": "OAuth state verified; token exchange remains gated until credentials are configured.",
        }

    @fastapi_app.get("/oauth/jobber/callback")
    async def jobber_oauth_callback(code: str | None = None, state: str | None = None) -> dict[str, Any]:
        return await _handle_oauth_callback("jobber", code, state)

    @fastapi_app.get("/oauth/qbo/callback")
    async def qbo_oauth_callback(
        code: str | None = None,
        state: str | None = None,
        realmId: str | None = None,
    ) -> dict[str, Any]:
        return await _handle_oauth_callback("qbo", code, state, realm_id=realmId or "")

    @fastapi_app.get("/oauth/gmail/callback")
    async def gmail_oauth_callback(code: str | None = None, state: str | None = None) -> dict[str, Any]:
        return await _handle_oauth_callback("gmail", code, state)

    office_token_map = _parse_office_tokens(cfg.office_tokens)

    def _require_office_principal(request: Request) -> str:
        if not office_token_map:
            raise HTTPException(status_code=503, detail="Office review tokens not configured")
        provided = request.headers.get("X-TLP-Office-Token", "").strip()
        provided_bytes = provided.encode("utf-8")
        matched_actor: str | None = None
        for token, actor in office_token_map.items():
            if hmac.compare_digest(provided_bytes, token.encode("utf-8")):
                matched_actor = actor
        if not provided or matched_actor is None:
            raise HTTPException(status_code=401, detail="Invalid office review token")
        return matched_actor

    @fastapi_app.get("/office/drafts")
    async def office_list_drafts(request: Request) -> dict[str, Any]:
        _require_office_principal(request)
        drafts = active_store.list_drafts(limit=200)
        serialized = [d.model_dump() if hasattr(d, "model_dump") else d for d in drafts]
        return {"drafts": serialized}

    @fastapi_app.post("/office/drafts/{draft_id}/decision")
    async def office_decide_draft(draft_id: str, request: Request) -> dict[str, Any]:
        actor = _require_office_principal(request)
        if not isinstance(active_store, SurrealStore):
            raise HTTPException(status_code=503, detail="SurrealStore required for draft transitions")
        raw_body = await _read_capped_body(request, MAX_WEBHOOK_BYTES)
        try:
            parsed_json = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed_json, dict):
            raise HTTPException(status_code=422, detail="Request body must be a JSON object")
        try:
            decision = OfficeDecisionRequest.model_validate(parsed_json)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        try:
            updated = active_store.transition_draft(
                draft_id,
                expected_content_hash=decision.expected_content_hash,
                new_state=decision.new_state,
                actor=actor,
                actor_role="office",
                reason=decision.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if decision.new_state == "approved":
            active_store.append_audit(
                actor=actor,
                action="office.draft.dispatch_ready",
                target_id=draft_id,
                details={
                    "draft_type": updated.get("draft_type", ""),
                    "content_hash": updated.get("content_hash", ""),
                    "hook_configured": on_draft_approved is not None,
                },
            )
            if on_draft_approved is not None:
                await on_draft_approved(updated)
        return {"ok": True, "draft": updated}

    @fastapi_app.post("/webhooks/twilio/sms")
    async def twilio_sms_webhook(request: Request) -> Response:
        raw_body = await _read_capped_body(request, MAX_WEBHOOK_BYTES)
        pairs = parse_qsl(raw_body.decode("utf-8", errors="replace"), keep_blank_values=True)
        expected_url = f"{cfg.public_base_url.rstrip('/')}/webhooks/twilio/sms"
        signature = request.headers.get("X-Twilio-Signature")
        if not verify_twilio_signature(expected_url, pairs, signature, cfg.twilio_auth_token):
            active_store.append_audit(
                actor="twilio_sms",
                action="webhook.twilio_sms.invalid_signature",
                target_id=_first_param(pairs, "MessageSid") or None,
                details={},
            )
            raise HTTPException(status_code=401, detail="Invalid Twilio webhook signature")

        from_phone = normalize_phone_e164(_first_param(pairs, "From"))
        message_sid = _first_param(pairs, "MessageSid").strip() or "missing-sid"
        body_text = _first_param(pairs, "Body").strip()

        if active_store.is_blocked(from_phone):
            active_store.append_audit(
                actor=from_phone or "unknown",
                action="webhook.twilio_sms.blocked",
                target_id=message_sid,
                details={},
            )
            return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)

        # Claim MessageSid atomically first so concurrent duplicate deliveries cannot double-create drafts.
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

        # Deterministic role-scoped admin slash commands never pass through an LLM.
        if body_text.startswith("/"):
            try:
                cmd_result = handle_admin_slash_command(
                    active_store,
                    from_phone,
                    body_text,
                    admin_phones=admin_phones,
                )
            except ValueError as exc:
                active_store.append_audit(
                    actor=from_phone or "unknown",
                    action="webhook.twilio_sms.admin_cmd_invalid",
                    target_id=message_sid,
                    details={"error": str(exc)},
                )
                return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)
            if cmd_result.get("handled"):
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
            try:
                parsed = active_sms_parser(body_text)
                if len(parsed.summary.strip()) < 3:
                    raise ValidationError.from_exception_data(
                        "SmsParsedCrewUpdate",
                        [{"type": "string_too_short", "loc": ("summary",), "input": parsed.summary, "ctx": {"min_length": 3}}],
                    )
                summary_text = parsed.summary[:1000]
                if parsed.needs_clarification and "[needs_clarification]" not in summary_text:
                    summary_text = f"{summary_text} [needs_clarification]"
                log_crew_update_draft(
                    tool_ctx,
                    worker_phone=from_phone,
                    job_reference=parsed.job_reference,
                    summary=summary_text[:1000],
                    hours_reported=parsed.hours_reported,
                    materials_note=parsed.materials_note,
                )
            except ValidationError as exc:
                active_store.append_audit(
                    actor=from_phone,
                    action="webhook.twilio_sms.rejected_invalid",
                    target_id=message_sid,
                    details={"error": str(exc.error_count())},
                )
            except Exception as exc:
                active_store.append_audit(
                    actor=from_phone,
                    action="webhook.twilio_sms.processing_failed",
                    target_id=message_sid,
                    details={"error": type(exc).__name__},
                )

        # Process any MMS media attachments (receipts / site photos) with SHA-256 dedup & archival.
        try:
            num_media = min(10, max(0, int(_first_param(pairs, "NumMedia") or "0")))
        except ValueError:
            num_media = 0
        if num_media > 0:
            twilio_client = TwilioRcsClient(
                account_sid=cfg.twilio_account_sid,
                auth_token=cfg.twilio_auth_token,
            )
            for idx in range(num_media):
                media_url = _first_param(pairs, f"MediaUrl{idx}").strip()
                content_type = _first_param(pairs, f"MediaContentType{idx}").strip() or "application/octet-stream"
                if not media_url:
                    continue
                archived: dict[str, Any] = {}
                if cfg.twilio_account_sid and cfg.twilio_auth_token and media_url.startswith("https://"):
                    try:
                        data, fetched_ct, _digest = await twilio_client.fetch_media_bytes(media_url)
                        archived = save_media_bytes(
                            cfg.media_archive_dir,
                            data,
                            fetched_ct or content_type,
                        )
                    except Exception as exc:
                        active_store.append_audit(
                            actor=from_phone,
                            action="webhook.twilio_mms.fetch_failed",
                            target_id=message_sid,
                            details={"index": idx, "error": type(exc).__name__},
                        )
                active_store.create_draft(
                    draft_type="customer_photo",
                    payload={
                        "message_sid": message_sid,
                        "worker_phone": from_phone,
                        "media_url": media_url,
                        "content_type": content_type,
                        "caption": body_text[:500],
                        "sha256": archived.get("sha256", ""),
                        "relative_path": archived.get("relative_path", ""),
                        "size_bytes": archived.get("size_bytes", 0),
                    },
                    created_by_phone=from_phone,
                    dedup_key=f"mms:{archived['sha256']}" if archived.get("sha256") else None,
                    audit_actor=from_phone,
                    audit_action="webhook.twilio_mms.staged",
                )

        return Response(content=EMPTY_TWIML, media_type="application/xml", status_code=200)

    @fastapi_app.post("/webhooks/openai/sip")
    async def openai_sip_webhook(request: Request) -> dict[str, Any]:
        raw_body = await _read_capped_body(request, MAX_WEBHOOK_BYTES)

        missing_headers = [h for h in REQUIRED_OPENAI_WEBHOOK_HEADERS if h not in request.headers]
        if missing_headers:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required webhook headers: {', '.join(missing_headers)}",
            )

        if not cfg.openai_webhook_secret:
            active_store.append_audit(
                actor="openai_sip",
                action="webhook.openai_sip.misconfigured",
                target_id=None,
                details={"reason": "missing_openai_webhook_secret"},
            )
            raise HTTPException(status_code=503, detail="OpenAI webhook secret not configured")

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

        if (
            call_id in pending_calls
            or registry.is_active(call_id)
            or active_store.has_intake_event("openai_sip", call_id)
        ):
            return {"status": "duplicate", "call_id": call_id}

        caller_phone = caller_phone_from_sip_headers(sip_headers)
        to_number = phone_from_sip_uri(sip_header_value(sip_headers, "To"))
        is_crew_line = bool(crew_number_e164 and to_number == crew_number_e164)

        if active_store.is_blocked(caller_phone):
            await reject_call(client, call_id)
            active_store.record_intake_event(
                IntakeEvent(
                    source="openai_sip",
                    external_id=call_id,
                    caller_phone=caller_phone,
                    payload={"call_id": call_id, "outcome": "blocked"},
                )
            )
            active_store.append_audit(
                actor=caller_phone or "unknown",
                action="webhook.openai_sip.rejected_blocked",
                target_id=call_id,
                details={},
            )
            return {"status": "rejected", "call_id": call_id}

        if is_crew_line and active_store.get_active_worker(caller_phone) is None:
            await reject_call(client, call_id)
            active_store.record_intake_event(
                IntakeEvent(
                    source="openai_sip",
                    external_id=call_id,
                    caller_phone=caller_phone,
                    payload={"call_id": call_id, "outcome": "unauthorized_crew_line"},
                )
            )
            active_store.append_audit(
                actor=caller_phone or "unknown",
                action="webhook.openai_sip.rejected_crew_line",
                target_id=call_id,
                details={"to_number": to_number},
            )
            return {"status": "rejected", "call_id": call_id}

        pending_calls.add(call_id)
        try:
            payload = await build_accept_payload(
                tool_ctx,
                caller_phone,
                call_id=call_id,
                openai_client=client,
                crew_line=is_crew_line,
            )
            accepted = await accept_call(client, call_id, payload)
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Failed to accept SIP call") from exc
        finally:
            pending_calls.discard(call_id)

        active_store.record_intake_event(
            IntakeEvent(
                source="openai_sip",
                external_id=call_id,
                caller_phone=caller_phone,
                payload={"call_id": call_id, "accepted": accepted, "crew_line": is_crew_line},
            )
        )
        if not accepted:
            return {"status": "stale_call_ignored", "call_id": call_id}

        started = registry.register(
            call_id,
            lambda: active_observer(call_id, tool_ctx, caller_phone, is_crew_line),
        )
        return {"status": "accepted" if started else "duplicate", "call_id": call_id}

    return fastapi_app
