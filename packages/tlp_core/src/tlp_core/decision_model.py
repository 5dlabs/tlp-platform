"""Async hosted Decision Model router targeting Google Gemini Decision 2.

Invariants:
- Falls back cleanly to deterministic local ``route_with_decision_model`` when no API key
  is configured, or fail-safe with ``flags["hosted_fallback"] = 1.0`` on network errors,
  timeouts, non-200 HTTP statuses, or malformed model payloads.
- Never trusts model-supplied tool lists: ``allowed_tools`` is always derived strictly from
  ``OFFICE_TOOL_BUCKETS[route]`` intersected with ``TOOL_ROLES`` for ``principal_role``.
- Fails closed to ``route="escalate"``, ``escalate_to_office=True``, ``allowed_tools=()``
  whenever confidence is below threshold, the route is outside ``OFFICE_TOOL_BUCKETS``, or
  the principal has no permitted tools in that bucket.
- Always preserves ``raw_utterance`` verbatim in the returned ``RoutedDispatch``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Any

import httpx

from tlp_core.access import Role, TOOL_ROLES
from tlp_core.phase4_tools import (
    OFFICE_TOOL_BUCKETS,
    RoutedDispatch,
    route_with_decision_model,
)

VALID_ROUTES: tuple[str, ...] = (*OFFICE_TOOL_BUCKETS.keys(), "escalate")

_SYSTEM_INSTRUCTION = (
    "You are the Three Little Pigs Masonry preliminary inbound message classifier. "
    "Classify the user's raw utterance into exactly one route from: "
    f"{', '.join(VALID_ROUTES)}. "
    "Return strictly valid JSON with keys: "
    '"route" (string), "confidence" (number between 0.0 and 1.0), and '
    '"intent_framing" (concise one-sentence summary of the intent). '
    'If the intent is ambiguous, out of scope, or low confidence, return route "escalate".'
)

_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "route": {
            "type": "STRING",
            "enum": list(VALID_ROUTES),
        },
        "confidence": {
            "type": "NUMBER",
        },
        "intent_framing": {
            "type": "STRING",
        },
    },
    "required": ["route", "confidence", "intent_framing"],
}


@dataclass(frozen=True)
class HostedDecisionConfig:
    """Configuration for the hosted Gemini Decision 2 routing endpoint."""

    api_key: str = ""
    model: str = "gemini-decision-2"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: float = 1.5
    confidence_threshold: float = 0.65


def _build_request_payload(raw_utterance: str) -> dict[str, Any]:
    return {
        "systemInstruction": {
            "parts": [{"text": _SYSTEM_INSTRUCTION}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": raw_utterance}],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": _RESPONSE_SCHEMA,
        },
    }


def _extract_model_decision(body: Any) -> tuple[str, float, str]:
    """Extract and validate ``(route, confidence, intent_framing)`` from a Gemini JSON response."""
    if not isinstance(body, dict):
        raise ValueError("Response body is not a JSON object")

    payload: Any
    if "candidates" in body:
        candidates = body["candidates"]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Missing or empty candidates list")
        first = candidates[0]
        if not isinstance(first, dict):
            raise ValueError("Candidate entry is not an object")
        content = first.get("content")
        if not isinstance(content, dict):
            raise ValueError("Candidate missing content object")
        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError("Candidate content missing parts")
        text = parts[0].get("text") if isinstance(parts[0], dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Candidate part missing JSON text")
        payload = json.loads(text)
    else:
        payload = body

    if not isinstance(payload, dict):
        raise ValueError("Decision payload is not a JSON object")

    route = payload.get("route")
    raw_conf = payload.get("confidence")
    intent_framing = payload.get("intent_framing")

    if not isinstance(route, str) or not route.strip():
        raise ValueError("Decision payload missing valid route string")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError("Decision payload missing numeric confidence")
    confidence = float(raw_conf)
    if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
        raise ValueError("Decision confidence out of [0.0, 1.0] range")
    if not isinstance(intent_framing, str):
        raise ValueError("Decision payload missing intent_framing string")

    return route.strip().lower(), confidence, intent_framing.strip()


def _fallback_local(
    raw_utterance: str,
    *,
    principal_role: Role,
    confidence_threshold: float,
    mark_hosted_fallback: bool,
) -> RoutedDispatch:
    dispatch = route_with_decision_model(
        raw_utterance,
        principal_role=principal_role,
        confidence_threshold=confidence_threshold,
    )
    if not mark_hosted_fallback:
        return dispatch
    return replace(dispatch, flags={**dispatch.flags, "hosted_fallback": 1.0})


async def route_inbound_message(
    raw_utterance: str,
    *,
    principal_role: Role,
    config: HostedDecisionConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> RoutedDispatch:
    """Route an inbound utterance via hosted Gemini Decision 2 with strict local fallback and RBAC."""
    if config is None or not config.api_key.strip():
        threshold = config.confidence_threshold if config is not None else 0.65
        return _fallback_local(
            raw_utterance,
            principal_role=principal_role,
            confidence_threshold=threshold,
            mark_hosted_fallback=False,
        )

    url = f"{config.base_url.rstrip('/')}/models/{config.model}:generateContent"
    headers = {
        "x-goog-api-key": config.api_key,
        "content-type": "application/json",
    }
    request_body = _build_request_payload(raw_utterance)

    try:
        if http_client is not None:
            response = await http_client.post(
                url,
                headers=headers,
                json=request_body,
                timeout=config.timeout_seconds,
            )
        else:
            async with httpx.AsyncClient(timeout=config.timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers=headers,
                    json=request_body,
                    timeout=config.timeout_seconds,
                )

        if response.status_code != 200:
            return _fallback_local(
                raw_utterance,
                principal_role=principal_role,
                confidence_threshold=config.confidence_threshold,
                mark_hosted_fallback=True,
            )

        route, confidence, intent_framing = _extract_model_decision(response.json())
    except (httpx.HTTPError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return _fallback_local(
            raw_utterance,
            principal_role=principal_role,
            confidence_threshold=config.confidence_threshold,
            mark_hosted_fallback=True,
        )

    # Invariant 2: fail closed on low confidence or unknown / escalate route.
    if confidence < config.confidence_threshold or route not in OFFICE_TOOL_BUCKETS:
        return RoutedDispatch(
            route="escalate",
            confidence=confidence,
            escalate_to_office=True,
            allowed_tools=(),
            intent_framing=(
                intent_framing
                or "Intent confidence is low; summarize clearly and escalate to office review."
            ),
            raw_utterance=raw_utterance,
            flags={},
        )

    # Invariant 1: filter strictly against OFFICE_TOOL_BUCKETS[route] AND TOOL_ROLES.
    allowed_tools = tuple(
        tool_name
        for tool_name in OFFICE_TOOL_BUCKETS[route]
        if principal_role in TOOL_ROLES.get(tool_name, frozenset())
    )
    if not allowed_tools:
        return RoutedDispatch(
            route="escalate",
            confidence=confidence,
            escalate_to_office=True,
            allowed_tools=(),
            intent_framing="Caller role is not authorized for this route; summarize and escalate to office.",
            raw_utterance=raw_utterance,
            flags={},
        )

    return RoutedDispatch(
        route=route,
        confidence=confidence,
        escalate_to_office=False,
        allowed_tools=allowed_tools,
        intent_framing=intent_framing,
        raw_utterance=raw_utterance,
        flags={},
    )


__all__ = [
    "HostedDecisionConfig",
    "VALID_ROUTES",
    "route_inbound_message",
]
