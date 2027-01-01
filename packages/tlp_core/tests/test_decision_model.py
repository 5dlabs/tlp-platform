"""Offline tests for the hosted Gemini Decision 2 router (tlp_core.decision_model)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tlp_core.decision_model import HostedDecisionConfig, route_inbound_message
from tlp_core.phase4_tools import OFFICE_TOOL_BUCKETS


def _gemini_response(payload: dict[str, Any], *, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": json.dumps(payload)},
                        ]
                    }
                }
            ]
        },
    )


def _client_with_handler(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_no_config_or_empty_api_key_falls_back_to_local_without_fallback_flag() -> None:
    utterance = "Check overdue invoices for Smith"

    res_none = await route_inbound_message(utterance, principal_role="office", config=None)
    assert res_none.route == "invoicing"
    assert res_none.escalate_to_office is False
    assert res_none.allowed_tools == OFFICE_TOOL_BUCKETS["invoicing"]
    assert res_none.raw_utterance == utterance
    assert "hosted_fallback" not in res_none.flags

    res_empty = await route_inbound_message(
        utterance,
        principal_role="office",
        config=HostedDecisionConfig(api_key=""),
    )
    assert res_empty.route == "invoicing"
    assert res_empty.raw_utterance == utterance
    assert "hosted_fallback" not in res_empty.flags


async def test_hosted_happy_path_targets_gemini_decision_2_and_filters_tools() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _gemini_response(
            {
                "route": "reporting",
                "confidence": 0.94,
                "intent_framing": "Run variance and daily brief analytics for owner.",
                # Even if a model hallucinates extra tools, router must ignore them.
                "allowed_tools": ["drop_all_tables", "reports_analyze_waste_and_variance"],
            }
        )

    config = HostedDecisionConfig(api_key="test-key-123")
    utterance = "Show me waste and variance on this week's jobs"
    async with _client_with_handler(handler) as client:
        dispatch = await route_inbound_message(
            utterance,
            principal_role="owner",
            config=config,
            http_client=client,
        )

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-decision-2:generateContent"
    )
    assert captured["api_key"] == "test-key-123"
    assert captured["body"]["contents"][0]["parts"][0]["text"] == utterance
    assert dispatch.route == "reporting"
    assert dispatch.confidence == pytest.approx(0.94)
    assert dispatch.escalate_to_office is False
    assert dispatch.allowed_tools == OFFICE_TOOL_BUCKETS["reporting"]
    assert "drop_all_tables" not in dispatch.allowed_tools
    assert dispatch.intent_framing == "Run variance and daily brief analytics for owner."
    assert dispatch.raw_utterance == utterance
    assert "hosted_fallback" not in dispatch.flags


async def test_role_filtering_prevents_crew_from_getting_owner_or_office_tools() -> None:
    def reporting_handler(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            {
                "route": "reporting",
                "confidence": 0.95,
                "intent_framing": "Analyze profit and waste variance.",
            }
        )

    config = HostedDecisionConfig(api_key="test-key-123")
    async with _client_with_handler(reporting_handler) as client:
        # Crew has zero tools in "reporting" -> must fail closed to escalate.
        crew_dispatch = await route_inbound_message(
            "Give me the profit and waste report",
            principal_role="crew",
            config=config,
            http_client=client,
        )
        # Office gets generate_daily_brief, NOT owner-only reports_analyze_waste_and_variance.
        office_dispatch = await route_inbound_message(
            "Give me the daily brief and waste report",
            principal_role="office",
            config=config,
            http_client=client,
        )

    assert crew_dispatch.route == "escalate"
    assert crew_dispatch.escalate_to_office is True
    assert crew_dispatch.allowed_tools == ()

    assert office_dispatch.route == "reporting"
    assert office_dispatch.escalate_to_office is False
    assert office_dispatch.allowed_tools == ("generate_daily_brief",)
    assert "reports_analyze_waste_and_variance" not in office_dispatch.allowed_tools


async def test_role_filtering_crew_in_estimating_only_gets_permitted_subset() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            {
                "route": "estimating",
                "confidence": 0.91,
                "intent_framing": "Attach site photo and check scope.",
            }
        )

    config = HostedDecisionConfig(api_key="test-key-123")
    async with _client_with_handler(handler) as client:
        crew_dispatch = await route_inbound_message(
            "Here is a chimney photo from 123 King St",
            principal_role="crew",
            config=config,
            http_client=client,
        )

    assert crew_dispatch.route == "estimating"
    assert crew_dispatch.escalate_to_office is False
    assert crew_dispatch.allowed_tools == (
        "attach_customer_photo",
        "check_service_area_and_scope",
    )
    assert "generate_estimate_document" not in crew_dispatch.allowed_tools


async def test_low_confidence_and_unknown_route_fail_closed_to_escalate() -> None:
    def low_conf_handler(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            {
                "route": "invoicing",
                "confidence": 0.64,
                "intent_framing": "Possibly invoice related.",
            }
        )

    def unknown_route_handler(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            {
                "route": "payroll_admin",
                "confidence": 0.99,
                "intent_framing": "Hallucinated bucket.",
            }
        )

    config = HostedDecisionConfig(api_key="test-key-123", confidence_threshold=0.65)
    async with _client_with_handler(low_conf_handler) as client:
        low_conf = await route_inbound_message(
            "Maybe check that bill?",
            principal_role="owner",
            config=config,
            http_client=client,
        )
    assert low_conf.route == "escalate"
    assert low_conf.escalate_to_office is True
    assert low_conf.allowed_tools == ()
    assert low_conf.confidence == pytest.approx(0.64)

    async with _client_with_handler(unknown_route_handler) as client:
        unknown = await route_inbound_message(
            "Run payroll",
            principal_role="owner",
            config=config,
            http_client=client,
        )
    assert unknown.route == "escalate"
    assert unknown.escalate_to_office is True
    assert unknown.allowed_tools == ()


@pytest.mark.parametrize(
    "failure_mode",
    ["timeout", "connect_error", "http_500", "malformed_json", "invalid_schema"],
)
async def test_hosted_failures_fall_back_safely_to_local_router(failure_mode: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if failure_mode == "timeout":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if failure_mode == "connect_error":
            raise httpx.ConnectError("simulated network error", request=request)
        if failure_mode == "http_500":
            return httpx.Response(500, text="Internal Server Error")
        if failure_mode == "malformed_json":
            return httpx.Response(200, content=b"{not-valid-json")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"route": 123}'}]}}]},
        )

    utterance = "List overdue invoices please"
    config = HostedDecisionConfig(api_key="test-key-123")
    async with _client_with_handler(handler) as client:
        dispatch = await route_inbound_message(
            utterance,
            principal_role="office",
            config=config,
            http_client=client,
        )

    assert dispatch.route == "invoicing"
    assert dispatch.escalate_to_office is False
    assert dispatch.allowed_tools == OFFICE_TOOL_BUCKETS["invoicing"]
    assert dispatch.flags["hosted_fallback"] == 1.0
    assert dispatch.raw_utterance == utterance


async def test_raw_utterance_preserved_verbatim_across_all_paths() -> None:
    tricky_utterance = "  URGENT:  chimney leak at 42 Elm St.\n\tCall me back ASAP!!  "
    config = HostedDecisionConfig(api_key="test-key-123")

    # 1. Hosted happy path
    async with _client_with_handler(
        lambda req: _gemini_response(
            {"route": "comms", "confidence": 0.92, "intent_framing": "Urgent callback."}
        )
    ) as client:
        hosted = await route_inbound_message(
            tricky_utterance, principal_role="office", config=config, http_client=client
        )
    assert hosted.raw_utterance == tricky_utterance

    # 2. Hosted low-confidence escalation
    async with _client_with_handler(
        lambda req: _gemini_response(
            {"route": "comms", "confidence": 0.2, "intent_framing": "Unclear."}
        )
    ) as client:
        escalated = await route_inbound_message(
            tricky_utterance, principal_role="office", config=config, http_client=client
        )
    assert escalated.raw_utterance == tricky_utterance

    # 3. Hosted error fallback
    async with _client_with_handler(lambda req: httpx.Response(503)) as client:
        fallback = await route_inbound_message(
            tricky_utterance, principal_role="office", config=config, http_client=client
        )
    assert fallback.raw_utterance == tricky_utterance
    assert fallback.flags["hosted_fallback"] == 1.0
