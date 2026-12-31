"""Tracing processor capturing trace summaries and token usage without leaking raw transcripts by default."""

from __future__ import annotations

import json
import os
from collections import deque
from typing import Any

from agents import TracingProcessor
from agents.tracing import Span, Trace

from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore


def _safe_json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _extract_usage(span_data: Any) -> dict[str, int]:
    usage = getattr(span_data, "usage", None)
    if usage is None:
        resp = getattr(span_data, "response", None)
        usage = getattr(resp, "usage", None) if resp is not None else None
    if usage is None:
        return {}
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (inp + out))
    else:
        inp = int(getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None) or 0)
        out = int(getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None) or 0)
        total = int(getattr(usage, "total_tokens", None) or (inp + out))
    if inp == 0 and out == 0 and total == 0:
        return {}
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}


class TLPAuditTracingProcessor(TracingProcessor):
    """Aggregates spans and token usage per trace and emits one audit_log summary on trace end."""

    def __init__(
        self,
        store: Store | SurrealStore | None = None,
        *,
        log_transcripts: bool | None = None,
        max_events: int = 500,
    ) -> None:
        self._store = store
        self._log_transcripts = log_transcripts
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._trace_usage: dict[str, dict[str, int]] = {}
        self._trace_span_counts: dict[str, int] = {}

    def _should_log_transcripts(self) -> bool:
        if self._log_transcripts is not None:
            return self._log_transcripts
        return os.getenv("TWILIO_SIP_LOG_TRANSCRIPTS") == "1"

    def on_trace_start(self, trace: Trace) -> None:
        trace_id = str(getattr(trace, "trace_id", "") or "")
        if trace_id:
            self._trace_usage[trace_id] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            self._trace_span_counts[trace_id] = 0

    def on_trace_end(self, trace: Trace) -> None:
        trace_id = str(getattr(trace, "trace_id", "") or "")
        usage = self._trace_usage.pop(trace_id, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        span_count = self._trace_span_counts.pop(trace_id, 0)
        if self._store is not None:
            self._store.append_audit(
                actor="openai_tracing",
                action="trace.completed",
                target_id=trace_id or None,
                details={
                    "trace_id": trace_id,
                    "span_count": span_count,
                    "usage": usage,
                },
            )

    def on_span_start(self, span: Span[Any]) -> None:
        del span

    def on_span_end(self, span: Span[Any]) -> None:
        span_data = getattr(span, "span_data", None)
        trace_id = str(getattr(span, "trace_id", "") or "")
        span_type = str(getattr(span_data, "type", "unknown"))
        name = str(getattr(span_data, "name", "") or "")
        usage = _extract_usage(span_data)

        record: dict[str, Any] = {
            "trace_id": trace_id or None,
            "span_id": getattr(span, "span_id", None),
            "span_type": span_type,
            "name": name,
        }
        if usage:
            record["usage"] = usage
            if trace_id:
                totals = self._trace_usage.setdefault(
                    trace_id, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                )
                totals["input_tokens"] += usage["input_tokens"]
                totals["output_tokens"] += usage["output_tokens"]
                totals["total_tokens"] += usage["total_tokens"]
        if trace_id:
            self._trace_span_counts[trace_id] = self._trace_span_counts.get(trace_id, 0) + 1
        if self._should_log_transcripts():
            record["input"] = _safe_json(getattr(span_data, "input", None))
            record["output"] = _safe_json(getattr(span_data, "output", None))
        self.events.append(record)

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


__all__ = ["TLPAuditTracingProcessor"]
