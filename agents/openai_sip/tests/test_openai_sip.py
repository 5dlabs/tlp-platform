from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from agents.tool_context import ToolContext
from openai import NotFoundError
from openai.types.webhooks.realtime_call_incoming_webhook_event import (
    RealtimeCallIncomingWebhookEvent,
)

from tlp_core.access import Principal
from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_livekit_agent.agent import CrewUpdateAgent, LeadIntakeAgent, TriageAgent
from tlp_openai_sip.multimodal import build_office_assistant_agent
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
    reject_call,
    sensitive_leak_guardrail,
    sip_header_value,
    starting_agent,
    validate_sip_turn_detection,
)


def _make_ctx() -> TLPToolContext:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    return TLPToolContext(store=store, office_transfer_target="tel:+14165550100")


class _FakeCallsAPI:
    def __init__(self, *, accept_404: bool = False, fail_refer: bool = False) -> None:
        self._accept_404 = accept_404
        self._fail_refer = fail_refer
        self.accepted: list[tuple[str, dict[str, Any]]] = []
        self.referred: list[tuple[str, str]] = []
        self.rejected: list[tuple[str, int]] = []

    async def accept(self, call_id: str, **kwargs: Any) -> None:
        if self._accept_404:
            req = httpx.Request("POST", f"https://api.openai.com/v1/realtime/calls/{call_id}/accept")
            resp = httpx.Response(404, request=req)
            raise NotFoundError("not found", response=resp, body=None)
        self.accepted.append((call_id, kwargs))

    async def refer(self, call_id: str, *, target_uri: str) -> None:
        if self._fail_refer:
            raise RuntimeError("refer upstream failed")
        self.referred.append((call_id, target_uri))

    async def reject(self, call_id: str, *, status_code: int = 603) -> None:
        self.rejected.append((call_id, status_code))


class _FakeRealtimeNamespace:
    def __init__(self, calls: _FakeCallsAPI) -> None:
        self.calls = calls


class _FakeOpenAIClient:
    def __init__(self, *, accept_404: bool = False, fail_refer: bool = False) -> None:
        self.calls_api = _FakeCallsAPI(accept_404=accept_404, fail_refer=fail_refer)
        self.realtime = _FakeRealtimeNamespace(self.calls_api)


def test_agent_graph_tool_name_and_parameter_schema_parity_with_livekit() -> None:
    ctx = _make_ctx()
    oai_agents = build_agents(ctx, "+14165550199")
    assert registered_tool_names(oai_agents) == set(TOOL_NAMES)

    oai_schemas: dict[str, set[str]] = {}
    for agent in oai_agents:
        for t in agent.tools:
            props = set((t.params_json_schema or {}).get("properties", {}).keys())
            oai_schemas[t.name] = props

    lk_schemas: dict[str, set[str]] = {}
    for lk_agent in (TriageAgent(), LeadIntakeAgent(), CrewUpdateAgent()):
        for t in lk_agent.tools:
            info = getattr(t, "info", None)
            name = getattr(info, "name", "")
            if name in TOOL_NAMES:
                raw_params = getattr(info, "raw_schema", None)
                if raw_params is None:
                    # Inspect LiveKit FunctionTool signature parameters excluding self/context
                    import inspect

                    sig = inspect.signature(t)
                    lk_schemas[name] = {
                        p for p in sig.parameters.keys() if p not in ("self", "context")
                    }
                else:
                    lk_schemas[name] = set(raw_params.get("parameters", {}).get("properties", {}).keys())

    assert oai_schemas == lk_schemas

    # Non-worker triage does not expose crew handoff
    non_worker_triage, _, _ = build_agents(ctx, "+14165559999")
    assert len(non_worker_triage.handoffs) == 1
    assert len(oai_agents[0].handoffs) == 2

    # Crew line starts directly in CrewUpdateAgent for active worker
    entry = starting_agent(ctx, "+14165550199", crew_line=True)
    assert entry.name == "CrewUpdateAgent"


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_SIP_TURN_DETECTION_KEYS))
def test_validate_sip_turn_detection_rejects_forbidden_keys(bad_key: str) -> None:
    with pytest.raises(ValueError, match=bad_key):
        validate_sip_turn_detection({"type": "semantic_vad", bad_key: 1})


async def test_build_accept_payload_fields_and_no_nulls() -> None:
    ctx = _make_ctx()
    validate_sip_turn_detection(SESSION_SETTINGS["turn_detection"])  # type: ignore[arg-type]
    payload = await build_accept_payload(ctx, "+14165550123")

    assert payload["type"] == "realtime"
    assert payload.get("model") == "gpt-realtime-2.1"
    # Verify no top-level None values leak into accept payload
    assert all(v is not None for v in payload.values())

    audio_input = payload.get("audio", {}).get("input", {})
    assert audio_input.get("turn_detection", {}).get("type") == "semantic_vad"
    assert audio_input.get("transcription", {}).get("model") == "gpt-live-transcribe"


def test_caller_phone_extraction_from_typed_data_sip_headers() -> None:
    event = RealtimeCallIncomingWebhookEvent.model_validate(
        {
            "id": "evt_1",
            "created_at": 1700000000,
            "type": "realtime.call.incoming",
            "data": {
                "call_id": "rtc_typed_1",
                "sip_headers": [
                    {"name": "From", "value": '"Alex" <sip:+14165550123@pstn.twilio.com>;tag=abc'},
                    {"name": "To", "value": "<sip:+14165550999@sip.api.openai.com>"},
                ],
            },
        }
    )
    assert caller_phone_from_sip_headers(event.data.sip_headers) == "+14165550123"
    assert sip_header_value(event.data.sip_headers, "To") == "<sip:+14165550999@sip.api.openai.com>"
    assert caller_phone_from_sip_headers({"P-Asserted-Identity": "<tel:+14165550199>"}) == "+14165550199"
    assert caller_phone_from_sip_headers(None) == ""


@pytest.mark.parametrize(
    "leaked_text",
    [
        "Our subcontractor cost is 45 dollars per hour.",
        "The sub-contractor rate is $55.",
        "Our margin on this job is 30 percent.",
        "We pay the subs 40 dollars an hour.",
        "Use key sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz to call.",
        "Header is Bearer abcdef1234567890.",
    ],
)
async def test_output_guardrail_blocks_sensitive_phrases(leaked_text: str) -> None:
    res = await sensitive_leak_guardrail.guardrail_function(None, None, leaked_text)  # type: ignore[arg-type]
    assert res.tripwire_triggered is True


@pytest.mark.parametrize(
    "safe_text",
    [
        "Your estimate is scheduled for Thursday between 9 and 11 AM.",
        "I saved your quote request for office review and Barbara will follow up.",
    ],
)
async def test_output_guardrail_allows_safe_phrases(safe_text: str) -> None:
    res = await sensitive_leak_guardrail.guardrail_function(None, None, safe_text)  # type: ignore[arg-type]
    assert res.tripwire_triggered is False


async def test_office_transfer_tool_invokes_sip_refer() -> None:
    ctx = _make_ctx()
    fake_client = _FakeOpenAIClient()
    triage, _, _ = build_agents(
        ctx,
        "+14165550123",
        call_id="rtc_ref_1",
        openai_client=fake_client,  # type: ignore[arg-type]
    )
    transfer_tool = next(t for t in triage.tools if t.name == "request_office_transfer")
    args_json = json.dumps({"reason": "Speak with Barbara", "caller_name": "Alex", "urgency": "normal"})
    tool_ctx = ToolContext(
        context=None,
        tool_name="request_office_transfer",
        tool_call_id="tc_1",
        tool_arguments=args_json,
    )
    raw_res = await transfer_tool.on_invoke_tool(tool_ctx, args_json)
    result = json.loads(raw_res) if isinstance(raw_res, str) else raw_res
    assert result["ok"] is True
    assert result["sip_transferred"] is True
    assert fake_client.calls_api.referred == [("rtc_ref_1", "tel:+14165550100")]

    # Failed SIP REFER must surface an error rather than claiming success
    fail_client = _FakeOpenAIClient(fail_refer=True)
    fail_triage, _, _ = build_agents(
        ctx,
        "+14165550123",
        call_id="rtc_ref_fail",
        openai_client=fail_client,  # type: ignore[arg-type]
    )
    fail_tool = next(t for t in fail_triage.tools if t.name == "request_office_transfer")
    fail_raw = await fail_tool.on_invoke_tool(tool_ctx, args_json)
    fail_res = json.loads(fail_raw) if isinstance(fail_raw, str) else fail_raw
    assert fail_res["sip_transferred"] is False


async def test_accept_call_404_and_reject_call() -> None:
    client_404 = _FakeOpenAIClient(accept_404=True)
    accepted = await accept_call(client_404, "call_1", {"type": "realtime"})  # type: ignore[arg-type]
    assert accepted is False

    client_ok = _FakeOpenAIClient()
    assert await reject_call(client_ok, "call_spam", status_code=603) is True  # type: ignore[arg-type]
    assert client_ok.calls_api.rejected == [("call_spam", 603)]


async def test_call_registry_deduplicates_concurrent_tasks() -> None:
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


async def test_observe_call_normal_close_and_connect_failure() -> None:
    ctx = _make_ctx()

    class _NormalSession:
        async def __aenter__(self) -> _NormalSession:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def __aiter__(self) -> _NormalSession:
            return self

        async def __anext__(self) -> Any:
            raise StopAsyncIteration

    class _NormalRunner:
        async def run(self, *, model_config: dict[str, Any]) -> _NormalSession:
            assert model_config == {"call_id": "call_normal_1"}
            return _NormalSession()

    await observe_call(
        "call_normal_1",
        ctx,
        "+14165550123",
        log_transcripts=False,
        runner_factory=lambda _agent, _cfg: _NormalRunner(),
    )

    class _FailingRunner:
        async def run(self, *, model_config: dict[str, Any]) -> Any:
            del model_config
            raise RuntimeError("connect failed")

    # Connect-time failure must be caught cleanly (no unhandled task exception)
    await observe_call(
        "call_fail_1",
        ctx,
        "+14165550123",
        log_transcripts=False,
        runner_factory=lambda _agent, _cfg: _FailingRunner(),
    )


async def test_office_assistant_branded_docs_ops_tools_and_rbac() -> None:
    ctx = _make_ctx()
    expected_new_tools = {
        "generate_quote_document",
        "generate_contract_document",
        "generate_work_order_document",
        "dispatch_check_readiness",
        "materials_lookup_job_spec",
        "address_get_dossier",
        "warranty_list_and_log_deficiency",
        "quotes_list_stale_and_close_rate",
        "leads_list_unanswered",
    }
    mutating_new_tools = {
        "generate_quote_document",
        "generate_contract_document",
        "generate_work_order_document",
        "warranty_list_and_log_deficiency",
    }
    readonly_new_tools = expected_new_tools - mutating_new_tools

    office_agent = build_office_assistant_agent(
        ctx,
        principal=Principal("+14165550100", "office"),
        enable_web_search=False,
        enable_code_interpreter=False,
    )
    tools_by_name = {getattr(t, "name", ""): t for t in office_agent.tools}
    assert expected_new_tools.issubset(tools_by_name.keys())
    for name in mutating_new_tools:
        assert tools_by_name[name].needs_approval is True, f"{name} must require approval"
    for name in readonly_new_tools:
        assert not tools_by_name[name].needs_approval, f"{name} should be read-only"

    async def _invoke(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw_args = json.dumps(payload)
        tc = ToolContext(
            context=None,
            tool_name=tool_name,
            tool_call_id=f"tc_{tool_name}",
            tool_arguments=raw_args,
        )
        raw_out = await tools_by_name[tool_name].on_invoke_tool(tc, raw_args)
        return json.loads(raw_out) if isinstance(raw_out, str) else raw_out

    quote_res = await _invoke(
        "generate_quote_document",
        {
            "owner_name": "Alex Homeowner",
            "service_address": "123 Brick Ln, Toronto",
            "phone": "+14165550123",
            "email": "alex@example.com",
            "scope_of_work": "Repoint front chimney",
        },
    )
    assert quote_res["ok"] is True
    assert quote_res["state"] == "pending_office_review"

    contract_res = await _invoke(
        "generate_contract_document",
        {
            "contract_number": "C-2027-01",
            "owner_name": "Alex Homeowner",
            "service_address": "123 Brick Ln, Toronto",
            "phone": "+14165550123",
            "email": "alex@example.com",
            "scope_of_work": "Repoint front chimney",
            "subtotal": 1000.0,
            "deposit_amount": 300.0,
        },
    )
    assert contract_res["ok"] is True
    assert contract_res["total"] == 1130.0

    wo_res = await _invoke(
        "generate_work_order_document",
        {
            "owner_name": "Alex Homeowner",
            "service_address": "123 Brick Ln, Toronto",
            "primary_contact_phone": "+14165550123",
            "email": "alex@example.com",
            "work_to_be_performed": "Repoint 40 sq ft chimney",
            "job_reference": "TLP-1042",
        },
    )
    assert wo_res["ok"] is True
    assert "$" not in wo_res["html"]

    def_res = await _invoke(
        "warranty_list_and_log_deficiency",
        {
            "job_number": "TLP-1042",
            "service_address": "123 Brick Ln, Toronto",
            "description": "Hairline mortar crack on cap",
            "deficiency_cost": 150.0,
        },
    )
    assert def_res["ok"] is True
    assert def_res["count"] == 1
    assert def_res["total_deficiency_cost"] == 150.0

    dossier_res = await _invoke("address_get_dossier", {"service_address": "123 Brick Ln, Toronto"})
    assert dossier_res["ok"] is True
    assert dossier_res["record_count"] == 4

    readiness_res = await _invoke(
        "dispatch_check_readiness",
        {
            "upcoming_jobs": [
                {
                    "job_number": "TLP-1042",
                    "service_address": "123 Brick Ln, Toronto",
                    "hours_until_start": 24,
                    "contract_signed": True,
                    "deposit_received": False,
                }
            ]
        },
    )
    assert readiness_res["ok"] is True
    assert readiness_res["blocked_count"] == 1

    mat_res = await _invoke(
        "materials_lookup_job_spec",
        {
            "job_specs": [
                {
                    "job_number": "TLP-1042",
                    "service_address": "123 Brick Ln, Toronto",
                    "stone_type": "Limestone",
                    "colour": "Buff",
                    "mortar_spec": "Type N",
                }
            ],
            "query": "TLP-1042",
            "yard_stock": {"limestone": 12.0},
        },
    )
    assert mat_res["ok"] is True
    assert mat_res["count"] == 1

    quotes_res = await _invoke(
        "quotes_list_stale_and_close_rate",
        {
            "quotes": [
                {"quote_id": "Q1", "status": "won", "estimator": "David"},
                {"quote_id": "Q2", "status": "lost", "estimator": "David"},
            ]
        },
    )
    assert quotes_res["ok"] is True
    assert quotes_res["overall_close_rate_pct"] == 50.0

    leads_res = await _invoke(
        "leads_list_unanswered",
        {
            "leads": [
                {
                    "lead_id": "L1",
                    "customer_name": "Pat",
                    "received_at": "2020-01-01T00:00:00Z",
                }
            ],
            "since_hours": 24.0,
        },
    )
    assert leads_res["ok"] is True
    assert leads_res["count"] == 1

    # Strict RBAC: customer and crew receive none of the 9 office/ops tools
    for denied_role in ("customer", "crew"):
        denied_agent = build_office_assistant_agent(
            ctx,
            principal=Principal("+14165550199", denied_role),
            enable_web_search=False,
            enable_code_interpreter=False,
        )
        denied_names = {getattr(t, "name", "") for t in denied_agent.tools}
        assert denied_names.isdisjoint(expected_new_tools)

    # Foreman receives only field-ops subset (work order, dispatch readiness, materials)
    foreman_agent = build_office_assistant_agent(
        ctx,
        principal=Principal("+14165550188", "foreman"),
        enable_web_search=False,
        enable_code_interpreter=False,
    )
    foreman_names = {getattr(t, "name", "") for t in foreman_agent.tools}
    assert {
        "generate_work_order_document",
        "dispatch_check_readiness",
        "materials_lookup_job_spec",
    }.issubset(foreman_names)
    assert foreman_names.isdisjoint(
        {
            "generate_quote_document",
            "generate_contract_document",
            "address_get_dossier",
            "warranty_list_and_log_deficiency",
            "quotes_list_stale_and_close_rate",
            "leads_list_unanswered",
        }
    )
