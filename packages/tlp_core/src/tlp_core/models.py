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

    source: Literal["twilio_sms", "openai_sip", "livekit_sip", "receipt_sha256"]
    external_id: str = Field(min_length=1, max_length=160)
    caller_phone: str = Field(default="", max_length=32)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class WorkerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phone_e164: str
    name: str
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    role: str = "crew"
    active: bool = True


ExtendedDraftType = Literal[
    "quote_request",
    "crew_update",
    "office_transfer",
    "job_create",
    "bill",
    "purchase",
    "deposit_payment",
    "invoice",
    "labour_hours",
    "receipt_expense",
    "annotated_photo",
    "customer_photo",
    "customer_email",
    "estimate_document",
    "quote_document",
    "contract_document",
    "work_order",
    "invoice_document",
    "receipt_document",
    "letterhead_document",
    "deficiency_record",
    "invoice_reminder",
    "outbound_call",
    "sms_outbound",
    "crew_assignment",
    "callback_task",
]


class DraftRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str
    draft_type: ExtendedDraftType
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


# Phase 2 operational models (still zero second financial ledger).

DraftState = Literal[
    "draft",
    "pending_office_review",
    "conflict_flagged",
    "approved",
    "rejected",
    "posting",
    "posted",
    "failed_retryable",
    "blocked_closed_period",
]

QuotaMode = Literal[
    "normal",
    "alert",
    "pause_background_sync",
    "reserve_approved_writes_only",
    "hard_stop",
]


class JobCardBudget(BaseModel):
    """Internal 6-category expense budget stored alongside jobs (never customer-facing)."""

    model_config = ConfigDict(extra="forbid")

    materials: float = Field(default=0.0, ge=0.0)
    employee_labour: float = Field(default=0.0, ge=0.0)
    subcontractors: float = Field(default=0.0, ge=0.0)
    equipment_rentals: float = Field(default=0.0, ge=0.0)
    disposal_trucking: float = Field(default=0.0, ge=0.0)
    other_job_expenses: float = Field(default=0.0, ge=0.0)


class JobRecordModel(BaseModel):
    """Operational job metadata and 6-category cost budget (actuals remain in QuickBooks)."""

    model_config = ConfigDict(extra="forbid")

    job_number: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(default="", max_length=120)
    customer_phone_e164: str = Field(default="", max_length=32)
    work_type: str = Field(default="masonry", max_length=80)
    qbo_entity_id: str | None = Field(default=None, max_length=120)
    qbo_entity_type: Literal["sub_customer", "project"] = "sub_customer"
    contract_amount_net: float = Field(default=0.0, ge=0.0)
    budgets: JobCardBudget = Field(default_factory=JobCardBudget)
    status: str = Field(default="open", max_length=64)
    scheduled_window: str | None = Field(default=None, max_length=120)
    next_step: str = Field(default="", max_length=240)


class CoaMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qbo_account_id: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)


class QuotaStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    core_calls: int = Field(ge=0)
    coreplus_calls: int = Field(ge=0)
    monthly_limit: int = Field(gt=0)
    utilization_pct: float = Field(ge=0.0)
    mode: QuotaMode


class SmsParsedCrewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_reference: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=1000)
    hours_reported: float | None = Field(default=None, ge=0.0, le=24.0)
    materials_note: str | None = Field(default=None, max_length=500)
    needs_clarification: bool = False


class ReceiptExpenseDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendor: str = Field(min_length=1, max_length=160)
    expense_date: str = Field(min_length=8, max_length=32)
    total_amount: float = Field(ge=0.0)
    hst_amount: float | None = Field(default=None, ge=0.0)
    category: str = Field(default="materials", max_length=80)
    job_reference: str | None = Field(default=None, max_length=120)
    image_sha256: str = Field(min_length=8, max_length=64)


class AnnotatedPhotoDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_ref: str = Field(min_length=1, max_length=500)
    instruction: str = Field(min_length=3, max_length=1000)
    annotated_ref: str = Field(min_length=1, max_length=500)
    job_reference: str | None = Field(default=None, max_length=120)


class CustomerEmailDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_number: str = Field(min_length=1, max_length=64)
    template_type: str = Field(min_length=1, max_length=80)
    subject: str = Field(min_length=1, max_length=200)
    body_summary: str = Field(min_length=3, max_length=2000)


class CustomerPhotoRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(min_length=1, max_length=160)
    service_address: str = Field(min_length=1, max_length=240)
    address_key: str = Field(min_length=1, max_length=240)
    photo_ref: str = Field(min_length=1, max_length=500)
    job_reference: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=1000)
    attached_at: str = Field(default_factory=utc_now_iso)
