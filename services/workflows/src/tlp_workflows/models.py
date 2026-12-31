"""Pydantic v2 workflow inputs, signals, and state models for TLP Temporal workflows."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LeadStage = Literal[
    "lead",
    "awaiting_info",
    "draft_estimate",
    "quote_sent",
    "contract_requested",
    "contract_sent",
    "scheduled_and_work",
    "payment_collection",
    "satisfaction_check",
    "rectification",
    "follow_up",
    "completed",
    "closed_no_go",
]


class LeadWorkflowInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(min_length=1, max_length=160)
    customer_phone: str = Field(default="", max_length=32)
    customer_email: str = Field(default="", max_length=160)
    service_address: str = Field(min_length=3, max_length=240)
    city: str = Field(default="", max_length=80)
    lead_source: str = Field(default="phone", max_length=80)
    work_summary: str = Field(min_length=3, max_length=1000)
    estimator: str = Field(default="DF", max_length=80)
    content_sufficient: bool = True
    follow_up_delay_hours: int = Field(default=168, ge=1, le=720)


class LeadWorkflowState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: LeadStage = "lead"
    quote_draft_id: str = ""
    contract_draft_id: str = ""
    work_order_draft_id: str = ""
    invoice_draft_id: str = ""
    receipt_draft_id: str = ""
    follow_up_count: int = 0
    five_star_satisfied: bool | None = None
    rectified: bool | None = None
    review_requested: bool = False
    social_follow_requested: bool = False
    unsubscribed: bool = False
    notes: list[str] = Field(default_factory=list)


class DraftPostingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str = Field(min_length=1, max_length=120)
    expected_content_hash: str = Field(min_length=1, max_length=128)
    target_system: Literal["qbo", "jobber", "gmail", "twilio"] = "qbo"
    dry_run: bool = True


class DraftPostingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str
    final_state: str
    target_system: str
    external_id: str = ""


class TimesheetFallbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str = Field(min_length=1, max_length=120)
    expected_content_hash: str = Field(min_length=1, max_length=128)
    worker_name: str = Field(min_length=1, max_length=120)
    job_number: str = Field(min_length=1, max_length=80)
    work_date: str = Field(min_length=8, max_length=32)
    hours: float = Field(gt=0, le=24)
    dry_run: bool = True
    simulate_mfa_challenge: bool = False


class TimesheetFallbackResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: str
    status: Literal["posted", "already_posted", "escalated_aborted"]
    verified: bool
    human_intervened: bool = False
    external_ref: str = ""
    note: str = ""


class PreDispatchBriefInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upcoming_jobs: list[dict[str, Any]] = Field(default_factory=list)
    within_hours: int = Field(default=72, ge=1, le=336)
    overdue_invoices: list[dict[str, Any]] = Field(default_factory=list)
    variance_rows: list[dict[str, Any]] = Field(default_factory=list)


class PreDispatchBriefResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ready_count: int
    blocked_count: int
    blocked_job_numbers: list[str] = Field(default_factory=list)
    brief_roles_generated: list[str] = Field(default_factory=list)


class HoldbackArChaserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    holdbacks: list[dict[str, Any]] = Field(default_factory=list)
    invoices: list[dict[str, Any]] = Field(default_factory=list)
    as_of_date: str = Field(default="", max_length=32)
    stage_reminder_drafts: bool = True


class HoldbackArChaserResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_held: float
    releasable_holdback_count: int
    overdue_invoice_count: int
    staged_reminder_draft_ids: list[str] = Field(default_factory=list)


__all__ = [
    "DraftPostingInput",
    "DraftPostingResult",
    "HoldbackArChaserInput",
    "HoldbackArChaserResult",
    "LeadStage",
    "LeadWorkflowInput",
    "LeadWorkflowState",
    "PreDispatchBriefInput",
    "PreDispatchBriefResult",
    "TimesheetFallbackInput",
    "TimesheetFallbackResult",
]
