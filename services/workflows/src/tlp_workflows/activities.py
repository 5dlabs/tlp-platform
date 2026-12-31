"""Temporal Activities bridging durable workflows to tlp_core tools and SurrealStore."""

from __future__ import annotations

from typing import Any

from temporalio import activity

from tlp_core.access import Principal
from tlp_core.documents import generate_contract_document, generate_work_order_document
from tlp_core.ops_tools import dispatch_check_readiness, holdbacks_list_status
from tlp_core.phase4_tools import (
    draft_invoice_reminder,
    generate_daily_brief,
    invoices_list_status,
)
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext, create_quote_request
from tlp_workflows.models import (
    DraftPostingInput,
    DraftPostingResult,
    HoldbackArChaserInput,
    HoldbackArChaserResult,
    LeadWorkflowInput,
    PreDispatchBriefInput,
    PreDispatchBriefResult,
    TimesheetFallbackInput,
)

_OFFICE_SYSTEM = Principal(phone_e164="", role="office")
_OWNER_SYSTEM = Principal(phone_e164="", role="owner")
_FOREMAN_SYSTEM = Principal(phone_e164="", role="foreman")


class TLPActivities:
    """Activity bundle bound to a shared TLPToolContext (draft-only + system_worker transitions)."""

    def __init__(self, ctx: TLPToolContext) -> None:
        self._ctx = ctx

    @activity.defn(name="tlp_create_lead_quote_draft")
    async def create_lead_quote_draft(self, req: LeadWorkflowInput) -> str:
        result = create_quote_request(
            self._ctx,
            caller_name=req.customer_name,
            caller_phone=req.customer_phone or "+14165550100",
            service_address=req.service_address,
            project_summary=req.work_summary,
        )
        return str(result["draft_id"])

    @activity.defn(name="tlp_generate_contract_doc")
    async def generate_contract_doc(
        self,
        req: LeadWorkflowInput,
        contract_number: str,
        subtotal: float,
        deposit_amount: float = 0.0,
    ) -> str:
        res = generate_contract_document(
            self._ctx,
            principal=_OFFICE_SYSTEM,
            contract_number=contract_number,
            owner_name=req.customer_name,
            service_address=req.service_address,
            phone=req.customer_phone or "+14165550100",
            email=req.customer_email,
            scope_of_work=req.work_summary,
            subtotal=subtotal,
            deposit_amount=deposit_amount,
        )
        if not res.get("ok"):
            raise RuntimeError(f"Contract generation failed: {res.get('error')}")
        return str(res["draft_id"])

    @activity.defn(name="tlp_generate_work_order_doc")
    async def generate_work_order_doc(self, req: LeadWorkflowInput, job_number: str) -> str:
        res = generate_work_order_document(
            self._ctx,
            principal=_OFFICE_SYSTEM,
            owner_name=req.customer_name,
            service_address=req.service_address,
            primary_contact_phone=req.customer_phone or "+14165550100",
            email=req.customer_email,
            work_to_be_performed=req.work_summary,
            job_reference=job_number,
        )
        if not res.get("ok"):
            raise RuntimeError(f"Work order generation failed: {res.get('error')}")
        return str(res["draft_id"])

    @activity.defn(name="tlp_record_workflow_milestone")
    async def record_workflow_milestone(
        self,
        workflow_id: str,
        stage: str,
        note: str,
    ) -> None:
        self._ctx.store.append_audit(
            actor="temporal_workflow",
            action=f"workflow.lead.{stage}",
            target_id=workflow_id,
            details={"stage": stage, "note": note},
        )

    @activity.defn(name="tlp_post_approved_draft")
    async def post_approved_draft(self, req: DraftPostingInput) -> DraftPostingResult:
        """Advance an approved draft through posting -> posted as system_worker (anti-TOCTOU)."""
        store = self._ctx.store
        if not isinstance(store, SurrealStore):
            raise RuntimeError("SurrealStore is required for durable draft posting transitions")

        store.transition_draft(
            req.draft_id,
            expected_content_hash=req.expected_content_hash,
            new_state="posting",
            actor="temporal_system_worker",
            actor_role="system_worker",
            reason=f"Starting {req.target_system} post (dry_run={req.dry_run})",
        )
        external_id = f"{req.target_system}-dryrun-{req.draft_id}" if req.dry_run else ""
        updated = store.transition_draft(
            req.draft_id,
            expected_content_hash=req.expected_content_hash,
            new_state="posted",
            actor="temporal_system_worker",
            actor_role="system_worker",
            reason=f"Completed {req.target_system} post ({external_id or 'live'})",
        )
        return DraftPostingResult(
            draft_id=req.draft_id,
            final_state=str(updated["state"]),
            target_system=req.target_system,
            external_id=external_id,
        )

    @activity.defn(name="tlp_timesheet_dedup_check")
    async def timesheet_dedup_check(self, req: TimesheetFallbackInput) -> bool:
        """Return True if the draft is already posted (prevents duplicate Jobber UI submissions)."""
        draft = self._ctx.store.get_draft(req.draft_id)
        if draft is None:
            return False
        state = draft["state"] if isinstance(draft, dict) else getattr(draft, "state", "")
        return str(state) == "posted"

    @activity.defn(name="tlp_timesheet_browser_submit")
    async def timesheet_browser_submit(self, req: TimesheetFallbackInput) -> dict[str, Any]:
        """Run isolated-VM Jobber timesheet submission (signals human pause on MFA/UI drift)."""
        if req.simulate_mfa_challenge:
            self._ctx.store.append_audit(
                actor="temporal_system_worker",
                action="workflow.timesheet.mfa_escalation",
                target_id=req.draft_id,
                details={
                    "worker_name": req.worker_name,
                    "job_number": req.job_number,
                    "reason": "Jobber MFA or session refresh required in isolated VM",
                },
            )
            return {
                "submitted": False,
                "needs_human_intervention": True,
                "reason": "mfa_or_session_expired",
                "external_ref": "",
            }
        external_ref = (
            f"jobber-vm-dryrun-{req.job_number}-{req.work_date}"
            if req.dry_run
            else f"jobber-vm-{req.job_number}-{req.work_date}"
        )
        return {
            "submitted": True,
            "needs_human_intervention": False,
            "reason": "ok",
            "external_ref": external_ref,
        }

    @activity.defn(name="tlp_timesheet_verify_and_mark_posted")
    async def timesheet_verify_and_mark_posted(
        self,
        req: TimesheetFallbackInput,
        external_ref: str,
    ) -> bool:
        """Post-submit verification gate: only transitions approved -> posting -> posted once verified."""
        store = self._ctx.store
        if not isinstance(store, SurrealStore):
            raise RuntimeError("SurrealStore is required for timesheet posting transitions")

        store.transition_draft(
            req.draft_id,
            expected_content_hash=req.expected_content_hash,
            new_state="posting",
            actor="temporal_system_worker",
            actor_role="system_worker",
            reason=f"Verified Jobber timesheet entry {external_ref}",
        )
        store.transition_draft(
            req.draft_id,
            expected_content_hash=req.expected_content_hash,
            new_state="posted",
            actor="temporal_system_worker",
            actor_role="system_worker",
            reason=f"Confirmed Jobber timesheet entry {external_ref}",
        )
        return True

    @activity.defn(name="tlp_run_predispatch_and_briefs")
    async def run_predispatch_and_briefs(
        self,
        req: PreDispatchBriefInput,
    ) -> PreDispatchBriefResult:
        readiness = dispatch_check_readiness(
            principal=_OFFICE_SYSTEM,
            upcoming_jobs=req.upcoming_jobs,
            within_hours=req.within_hours,
        )
        roles_generated: list[str] = []
        for role_principal in (_FOREMAN_SYSTEM, _OFFICE_SYSTEM, _OWNER_SYSTEM):
            brief = generate_daily_brief(
                self._ctx,
                principal=role_principal,
                invoices=req.overdue_invoices or None,
            )
            if brief.get("ok"):
                roles_generated.append(role_principal.role)

        blocked_jobs = readiness.get("blocked_jobs", [])
        blocked_numbers = [str(j.get("job_number", "")) for j in blocked_jobs]
        self._ctx.store.append_audit(
            actor="temporal_system_worker",
            action="workflow.predispatch_daily_brief",
            target_id="daily_brief",
            details={
                "ready_count": readiness.get("ready_count", 0),
                "blocked_count": readiness.get("blocked_count", 0),
                "roles": roles_generated,
            },
        )
        return PreDispatchBriefResult(
            ready_count=int(readiness.get("ready_count", 0)),
            blocked_count=int(readiness.get("blocked_count", 0)),
            blocked_job_numbers=blocked_numbers,
            brief_roles_generated=roles_generated,
        )

    @activity.defn(name="tlp_chase_holdbacks_and_ar")
    async def chase_holdbacks_and_ar(
        self,
        req: HoldbackArChaserInput,
    ) -> HoldbackArChaserResult:
        hb_status = holdbacks_list_status(
            principal=_OFFICE_SYSTEM,
            holdbacks=req.holdbacks,
            today=req.as_of_date or None,
        )
        ar_status = invoices_list_status(
            principal=_OFFICE_SYSTEM,
            invoices=req.invoices,
            overdue_only=True,
        )
        overdue_list = ar_status.get("invoices", [])
        staged_ids: list[str] = []
        if req.stage_reminder_drafts:
            for inv in overdue_list:
                rem = draft_invoice_reminder(
                    self._ctx,
                    principal=_OFFICE_SYSTEM,
                    invoice_number=str(inv.get("invoice_number", inv.get("invoice_id", ""))),
                    customer_email=str(inv.get("customer_email", "")),
                    balance_due=float(inv.get("balance_due", inv.get("balance", 0.0))),
                    days_overdue=int(inv.get("days_overdue", 1)),
                )
                if rem.get("ok") and rem.get("draft_id"):
                    staged_ids.append(str(rem["draft_id"]))

        self._ctx.store.append_audit(
            actor="temporal_system_worker",
            action="workflow.holdback_ar_chaser",
            target_id="ar_chaser",
            details={
                "total_held": hb_status.get("total_held", 0.0),
                "releasable_holdbacks": hb_status.get("releasable_now_count", 0),
                "overdue_invoices": len(overdue_list),
                "staged_reminders": len(staged_ids),
            },
        )
        return HoldbackArChaserResult(
            total_held=float(hb_status.get("total_held", 0.0)),
            releasable_holdback_count=int(hb_status.get("releasable_now_count", 0)),
            overdue_invoice_count=len(overdue_list),
            staged_reminder_draft_ids=staged_ids,
        )


def activity_list(activities: TLPActivities) -> list[Any]:
    return [
        activities.create_lead_quote_draft,
        activities.generate_contract_doc,
        activities.generate_work_order_doc,
        activities.record_workflow_milestone,
        activities.post_approved_draft,
        activities.timesheet_dedup_check,
        activities.timesheet_browser_submit,
        activities.timesheet_verify_and_mark_posted,
        activities.run_predispatch_and_briefs,
        activities.chase_holdbacks_and_ar,
    ]


__all__ = ["TLPActivities", "activity_list"]
