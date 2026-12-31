"""Temporal Activities bridging durable workflows to tlp_core tools and SurrealStore."""

from __future__ import annotations

from typing import Any

from temporalio import activity

from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext, create_quote_request
from tlp_workflows.models import DraftPostingInput, DraftPostingResult, LeadWorkflowInput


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


def activity_list(activities: TLPActivities) -> list[Any]:
    return [
        activities.create_lead_quote_draft,
        activities.record_workflow_milestone,
        activities.post_approved_draft,
    ]


__all__ = ["TLPActivities", "activity_list"]
