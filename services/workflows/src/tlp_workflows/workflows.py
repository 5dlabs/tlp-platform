"""Durable Temporal workflows implementing Christine's TLP Lead Management, Posting, Timesheet Fallback, Pre-Dispatch, and AR Chaser flows."""

from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from tlp_workflows.models import (
        DraftPostingInput,
        DraftPostingResult,
        HoldbackArChaserInput,
        HoldbackArChaserResult,
        LeadWorkflowInput,
        LeadWorkflowState,
        PreDispatchBriefInput,
        PreDispatchBriefResult,
        TimesheetFallbackInput,
        TimesheetFallbackResult,
    )

_ACTIVITY_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=2),
    maximum_interval=timedelta(minutes=2),
    maximum_attempts=5,
)


@workflow.defn(name="LeadToQuoteToContractWorkflow")
class LeadToQuoteToContractWorkflow:
    """Implements Christine's 4-stage swimlane: LEAD -> QUOTE -> CONTRACT & PAYMENT -> FOLLOW-UP."""

    def __init__(self) -> None:
        self._state = LeadWorkflowState()
        self._info_received = False
        self._estimate_approved = False
        self._quote_decision: bool | None = None
        self._contract_signed: bool | None = None
        self._payment_collected = False
        self._satisfaction_five_star: bool | None = None
        self._rectified: bool | None = None
        self._unsubscribed = False

    @workflow.signal
    def submit_additional_info(self, note: str) -> None:
        self._state.notes.append(f"info:{note}")
        self._info_received = True

    @workflow.signal
    def approve_draft_estimate(self, note: str = "") -> None:
        if note:
            self._state.notes.append(f"df_approve:{note}")
        self._estimate_approved = True

    @workflow.signal
    def customer_quote_decision(self, proceed: bool, note: str = "") -> None:
        if note:
            self._state.notes.append(f"quote_decision:{note}")
        self._quote_decision = proceed

    @workflow.signal
    def contract_signed(self, signed: bool, note: str = "") -> None:
        if note:
            self._state.notes.append(f"contract:{note}")
        self._contract_signed = signed

    @workflow.signal
    def work_and_payment_completed(self, receipt_ref: str = "") -> None:
        self._state.receipt_draft_id = receipt_ref
        self._payment_collected = True

    @workflow.signal
    def record_satisfaction(self, five_star: bool, note: str = "") -> None:
        if note:
            self._state.notes.append(f"satisfaction:{note}")
        self._satisfaction_five_star = five_star
        self._state.five_star_satisfied = five_star

    @workflow.signal
    def rectification_outcome(self, rectified: bool, note: str = "") -> None:
        if note:
            self._state.notes.append(f"rectification:{note}")
        self._rectified = rectified
        self._state.rectified = rectified

    @workflow.signal
    def customer_unsubscribed(self) -> None:
        self._unsubscribed = True
        self._state.unsubscribed = True

    @workflow.query
    def get_state(self) -> LeadWorkflowState:
        return self._state

    async def _audit(self, stage: str, note: str) -> None:
        wf_id = workflow.info().workflow_id
        await workflow.execute_activity(
            "tlp_record_workflow_milestone",
            args=[wf_id, stage, note],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_ACTIVITY_RETRY,
        )

    @workflow.run
    async def run(self, req: LeadWorkflowInput) -> LeadWorkflowState:
        # ── Swimlane 1: LEAD ───────────────────────────────────────────────────
        self._state.stage = "lead"
        await self._audit("lead", f"Received lead for {req.service_address} ({req.lead_source})")

        if not req.content_sufficient:
            self._state.stage = "awaiting_info"
            await self._audit("awaiting_info", "Waiting for additional customer details")
            await workflow.wait_condition(lambda: self._info_received)

        self._state.stage = "draft_estimate"
        self._state.quote_draft_id = await workflow.execute_activity(
            "tlp_create_lead_quote_draft",
            args=[req],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_ACTIVITY_RETRY,
        )
        await self._audit("draft_estimate", f"Draft quote {self._state.quote_draft_id} sent to {req.estimator}")
        await workflow.wait_condition(lambda: self._estimate_approved)

        # ── Swimlane 2: QUOTE (with F/U 1 & F/U 2 timers) ─────────────────────
        self._state.stage = "quote_sent"
        await self._audit("quote_sent", "CA sent QUOTE and confirmed receipt")
        while self._quote_decision is None and self._state.follow_up_count < 2:
            try:
                await workflow.wait_condition(
                    lambda: self._quote_decision is not None,
                    timeout=timedelta(hours=req.follow_up_delay_hours),
                )
            except asyncio.TimeoutError:
                self._state.follow_up_count += 1
                await self._audit("quote_sent", f"Follow-up #{self._state.follow_up_count} timer fired")

        if self._quote_decision is None:
            await workflow.wait_condition(lambda: self._quote_decision is not None)

        if not self._quote_decision:
            self._state.stage = "closed_no_go"
            self._state.social_follow_requested = True
            await self._audit("closed_no_go", "Customer declined quote; Thank You + SM follow-up staged")
            return self._state

        self._state.stage = "contract_requested"
        await self._audit("contract_requested", "CA thanked customer and routed CONTRACT REQUEST to BN")

        # ── Swimlane 3: CONTRACT & PAYMENT ─────────────────────────────────────
        self._state.stage = "contract_sent"
        await self._audit("contract_sent", "BN created contract, reviewed with DF, and sent to customer")
        await workflow.wait_condition(lambda: self._contract_signed is not None)

        if not self._contract_signed:
            self._state.stage = "closed_no_go"
            self._state.social_follow_requested = True
            await self._audit("closed_no_go", "Contract not signed; Thank You + SM follow-up staged")
            return self._state

        self._state.stage = "scheduled_and_work"
        job_number = f"JOB-{workflow.info().workflow_id}"
        self._state.work_order_draft_id = await workflow.execute_activity(
            "tlp_generate_work_order_doc",
            args=[req, job_number],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_ACTIVITY_RETRY,
        )
        await self._audit(
            "scheduled_and_work",
            f"BN scheduled project and issued cost-free Work Order {self._state.work_order_draft_id}",
        )

        self._state.stage = "payment_collection"
        await workflow.wait_condition(lambda: self._payment_collected)
        await self._audit("payment_collection", "Work completed and payment collected by BN")

        self._state.stage = "satisfaction_check"
        await workflow.wait_condition(lambda: self._satisfaction_five_star is not None)

        if self._satisfaction_five_star:
            self._state.review_requested = True
        else:
            self._state.stage = "rectification"
            await self._audit("rectification", "Attempting to rectify customer concern")
            await workflow.wait_condition(lambda: self._rectified is not None)
            if self._rectified:
                self._state.review_requested = True
            else:
                self._state.social_follow_requested = True

        # ── Swimlane 4: FOLLOW-UP ──────────────────────────────────────────────
        self._state.stage = "follow_up"
        await self._audit(
            "follow_up",
            "Google Review requested" if self._state.review_requested else "Thank You + SM follow-up",
        )
        self._state.stage = "completed"
        return self._state


@workflow.defn(name="DraftPostingWorkflow")
class DraftPostingWorkflow:
    """Durable approved -> posting -> posted worker surviving rate limits and restarts."""

    @workflow.run
    async def run(self, req: DraftPostingInput) -> DraftPostingResult:
        return await workflow.execute_activity(
            "tlp_post_approved_draft",
            args=[req],
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=_ACTIVITY_RETRY,
        )


@workflow.defn(name="TimesheetBrowserFallbackWorkflow")
class TimesheetBrowserFallbackWorkflow:
    """Durable isolated-VM Jobber timesheet fallback with pre-submit dedup, MFA pause, and post-submit verification."""

    def __init__(self) -> None:
        self._operator_verified: bool | None = None
        self._operator_note: str = ""

    @workflow.signal
    def operator_resolved(self, verified: bool, note: str = "") -> None:
        self._operator_verified = verified
        self._operator_note = note

    @workflow.run
    async def run(self, req: TimesheetFallbackInput) -> TimesheetFallbackResult:
        already_posted = await workflow.execute_activity(
            "tlp_timesheet_dedup_check",
            args=[req],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_ACTIVITY_RETRY,
        )
        if already_posted:
            return TimesheetFallbackResult(
                draft_id=req.draft_id,
                status="already_posted",
                verified=True,
                note="Skipped duplicate submission; draft already posted.",
            )

        submit_res = await workflow.execute_activity(
            "tlp_timesheet_browser_submit",
            args=[req],
            start_to_close_timeout=timedelta(seconds=90),
            retry_policy=_ACTIVITY_RETRY,
        )
        human_intervened = False
        external_ref = str(submit_res.get("external_ref", ""))

        if submit_res.get("needs_human_intervention"):
            human_intervened = True
            await workflow.wait_condition(lambda: self._operator_verified is not None)
            if not self._operator_verified:
                return TimesheetFallbackResult(
                    draft_id=req.draft_id,
                    status="escalated_aborted",
                    verified=False,
                    human_intervened=True,
                    note=self._operator_note or "Operator aborted timesheet submission.",
                )
            external_ref = external_ref or f"jobber-operator-{req.job_number}-{req.work_date}"

        verified = await workflow.execute_activity(
            "tlp_timesheet_verify_and_mark_posted",
            args=[req, external_ref],
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=_ACTIVITY_RETRY,
        )
        return TimesheetFallbackResult(
            draft_id=req.draft_id,
            status="posted",
            verified=bool(verified),
            human_intervened=human_intervened,
            external_ref=external_ref,
            note=self._operator_note or "Verified in Jobber and marked posted.",
        )


@workflow.defn(name="PreDispatchAndDailyBriefWorkflow")
class PreDispatchAndDailyBriefWorkflow:
    """Scheduled 72h pre-dispatch gate audit + role-scoped Foreman/Barbara/David daily briefs."""

    @workflow.run
    async def run(self, req: PreDispatchBriefInput) -> PreDispatchBriefResult:
        return await workflow.execute_activity(
            "tlp_run_predispatch_and_briefs",
            args=[req],
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=_ACTIVITY_RETRY,
        )


@workflow.defn(name="HoldbackAndArChaserWorkflow")
class HoldbackAndArChaserWorkflow:
    """Scheduled holdback release tracker + overdue AR reminder draft stager (never sends live emails)."""

    @workflow.run
    async def run(self, req: HoldbackArChaserInput) -> HoldbackArChaserResult:
        return await workflow.execute_activity(
            "tlp_chase_holdbacks_and_ar",
            args=[req],
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=_ACTIVITY_RETRY,
        )


__all__ = [
    "DraftPostingWorkflow",
    "HoldbackAndArChaserWorkflow",
    "LeadToQuoteToContractWorkflow",
    "PreDispatchAndDailyBriefWorkflow",
    "TimesheetBrowserFallbackWorkflow",
]
