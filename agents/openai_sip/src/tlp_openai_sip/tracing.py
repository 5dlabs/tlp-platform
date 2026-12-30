"""Tracing processor capturing spans and usage without leaking raw transcripts by default."""

from __future__ import annotations

import os
from typing import Any

from agents import TracingProcessor
from agents.tracing import Span, Trace

from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore


class TLPAuditTracingProcessor(TracingProcessor):
    """Records completed agent/tool/handoff/guardrail spans while honoring TWILIO_SIP_LOG_TRANSCRIPTS."""

    def __init__(
        self,
        store: Store | SurrealStore | None = None,
        *,
        log_transcripts: bool | None = None,
    ) -> None:
        self._store = store
        self._log_transcripts = log_transcripts
        self.events: list[dict[str, Any]] = []

    def _should_log_transcripts(self) -> bool:
        if self._log_transcripts is not None:
            return self._log_transcripts
        return os.getenv("TWILIO_SIP_LOG_TRANSCRIPTS") == "1"

    def on_trace_start(self, trace: Trace) -> None:
        del trace

    def on_trace_end(self, trace: Trace) -> None:
        del trace

    def on_span_start(self, span: Span[Any]) -> None:
        del span

    def on_span_end(self, span: Span[Any]) -> None:
        span_data = getattr(span, "span_data", None)
        span_type = str(getattr(span_data, "type", "unknown"))
        name = str(getattr(span_data, "name", "") or "")
        record: dict[str, Any] = {
            "trace_id": getattr(span, "trace_id", None),
            "span_id": getattr(span, "span_id", None),
            "span_type": span_type,
            "name": name,
        }
        if self._should_log_transcripts():
            record["input"] = getattr(span_data, "input", None)
            record["output"] = getattr(span_data, "output", None)
        self.events.append(record)
        if self._store is not None:
            self._store.append_audit(
                actor="openai_tracing",
                action=f"trace.span.{span_type}",
                target_id=str(record["span_id"] or "") or None,
                details=record,
            )

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


__all__ = ["TLPAuditTracingProcessor"]
