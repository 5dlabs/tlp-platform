"""Shared Pydantic v2 domain models for Three Little Pigs Masonry.

Design boundary:
- Operational intake and draft records only — zero second financial ledger.
- Customer-facing job summaries must never expose subcontractor costs, rates, or margins.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class QuoteRequestDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caller_name: str = Field(min_length=1, max_length=120)
    caller_phone: str = Field(min_length=7, max_length=32)
    service_address: str = Field(min_length=3, max_length=240)
    project_summary: str = Field(min_length=3, max_length=1000)
    preferred_window: str | None = Field(default=None, max_length=120)


class CrewUpdateDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_phone: str = Field(min_length=7, max_length=32)
    job_reference: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=3, max_length=1000)
    hours_reported: float | None = Field(default=None, ge=0.0, le=24.0)
    materials_note: str | None = Field(default=None, max_length=500)


class AvailabilitySlot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str = Field(min_length=8, max_length=32)
    window: str = Field(min_length=3, max_length=64)
    estimator: str = Field(min_length=1, max_length=80)


class JobStatusSummary(BaseModel):
    """Customer-safe read-only job summary (strictly no financial/cost fields)."""

    model_config = ConfigDict(extra="forbid")

    job_reference: str = Field(min_length=1, max_length=120)
    status: str = Field(min_length=1, max_length=64)
    scheduled_window: str | None = Field(default=None, max_length=120)
    next_step: str = Field(min_length=1, max_length=240)


class CallTransferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caller_phone: str = Field(min_length=7, max_length=32)
    caller_name: str | None = Field(default=None, max_length=120)
    reason: str = Field(min_length=3, max_length=500)
    urgency: Literal["normal", "urgent"] = "normal"


class IntakeEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["twilio_sms", "openai_sip", "livekit_sip"]
    external_id: str = Field(min_length=1, max_length=160)
    caller_phone: str = Field(default="", max_length=32)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class WorkerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phone_e164: str
    name: str
    role: str = "crew"
    active: bool = True


class DraftRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str
    draft_type: Literal["quote_request", "crew_update", "office_transfer"]
    state: Literal["pending_office_review"] = "pending_office_review"
    content_hash: str
    payload: dict[str, Any]
    created_by_phone: str
    created_at: str


class AuditEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    actor: str
    action: str
    target_id: str | None
    details: dict[str, Any]
    created_at: str
