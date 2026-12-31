"""Pydantic v2 workflow inputs, signals, and state models for TLP Temporal workflows."""

from __future__ import annotations

from typing import Literal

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


__all__ = [
    "DraftPostingInput",
    "DraftPostingResult",
    "LeadStage",
    "LeadWorkflowInput",
    "LeadWorkflowState",
]
