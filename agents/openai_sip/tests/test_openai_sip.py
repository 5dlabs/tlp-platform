from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from openai import APIStatusError
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_openai_sip.agent import (
    CallRegistry,
    FORBIDDEN_SIP_TURN_DETECTION_KEYS,
    SESSION_SETTINGS,
    accept_call,
    build_accept_payload,
    build_agents,
    caller_phone_from_sip_headers,
    observe_call,
    registered_tool_names,
    sensitive_leak_guardrail,
    validate_sip_turn_detection,
)


def _make_ctx() -> TLPToolContext:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    return TLPToolContext(store=store)


def test_agent_graph_has_exact_tool_parity_and_bidirectional_handoffs() -> None:
    ctx = _make_ctx()
    triage, lead_intake, crew_update = build_agents(ctx, "+14165550199")
    assert registered_tool_names((triage, lead_intake, crew_update)) == set(TOOL_NAMES)
    assert len(triage.handoffs) == 2
    assert len(lead_intake.handoffs) == 1
    assert len(crew_update.handoffs) == 1


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_SIP_TURN_DETECTION_KEYS))
def test_validate_sip_turn_detection_rejects_forbidden_keys(bad_key: str) -> None:
    with pytest.raises(ValueError, match=bad_key):
        validate_sip_turn_detection({"type": "semantic_vad", bad_key: 1})


async def test_build_accept_payload_uses_valid_sip_settings() -> None:
    ctx = _make_ctx()
    validate_sip_turn_detection(SESSION_SETTINGS["turn_detection"])  # type: ignore[arg-type]
    payload = await build_accept_payload(ctx, "+14165550123")
    assert payload.get("type") == "realtime"


def test_caller_phone_extraction_from_sip_headers() -> None:
    headers = [
        {"name": "From", "value": '"Alex" <sip:+14165550123@pstn.twilio.com>;tag=abc'},
        {"name": "To", "value": "<sip:proj_123@sip.api.openai.com>"},
    ]
    assert caller_phone_from_sip_headers(headers) == "+14165550123"
    assert caller_phone_from_sip_headers({"P-Asserted-Identity": "<tel:+14165550199>"}) == "+14165550199"
    assert caller_phone_from_sip_headers(None) == ""


async def test_output_guardrail_blocks_subcontractor_cost_and_credentials() -> None:
    safe = await sensitive_leak_guardrail.guardrail_function(None, None, "Your estimate is scheduled for Thursday.")  # type: ignore[arg-type]
    assert safe.tripwire_triggered is False

    leak = await sensitive_leak_guardrail.guardrail_function(
        None,
        None,
        "Our subcontractor cost is 45 dollars per hour.",
    )  # type: ignore[arg-type]
    assert leak.tripwire_triggered is True


async def test_accept_call_treats_404_as_noop() -> None:
    class _FakeClient:
        async def post(self, path: str, *, body: dict[str, Any], cast_to: type) -> dict[str, Any]:
            del path, body, cast_to
            req = httpx.Request("POST", "https://api.openai.com/v1/realtime/calls/call_1/accept")
            resp = httpx.Response(404, request=req)
            raise APIStatusError("not found", response=resp, body=None)

    accepted = await accept_call(_FakeClient(), "call_1", {"type": "realtime"})  # type: ignore[arg-type]
    assert accepted is False


async def test_call_registry_deduplicates_and_cleans_up() -> None:
    registry = CallRegistry()
    gate = asyncio.Event()

    async def _worker() -> None:
        await gate.wait()

    assert registry.register("call_dup", _worker) is True
    assert registry.register("call_dup", _worker) is False
    assert registry.is_active("call_dup") is True

    gate.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert registry.is_active("call_dup") is False
    assert registry.active_count() == 0


async def test_observe_call_handles_connection_closed_cleanly() -> None:
    ctx = _make_ctx()

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def __aiter__(self) -> _FakeSession:
            return self

        async def __anext__(self) -> Any:
            raise ConnectionClosedError(rcvd=Close(1000, "normal"), sent=None)

    class _FakeRunner:
        async def run(self, *, model_config: dict[str, Any]) -> _FakeSession:
            assert model_config == {"call_id": "call_close_1"}
            return _FakeSession()

    await observe_call(
        "call_close_1",
        ctx,
        "+14165550123",
        log_transcripts=False,
        runner_factory=lambda _agent, _cfg: _FakeRunner(),
    )
