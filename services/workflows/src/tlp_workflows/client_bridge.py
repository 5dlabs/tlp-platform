"""Async Temporal client helper bridge for starting and querying TLP workflows.

Accepts any Temporal ``Client`` instance so callers can inject either a live
``connect_temporal_client(...)`` handle or ``WorkflowEnvironment.start_time_skipping().client``
in offline tests.
"""

from __future__ import annotations

import uuid

from temporalio.client import Client

from tlp_workflows.models import (
    DraftPostingInput,
    LeadWorkflowInput,
    LeadWorkflowState,
    TimesheetFallbackInput,
)
from tlp_workflows.workflows import (
    DraftPostingWorkflow,
    LeadToQuoteToContractWorkflow,
    TimesheetBrowserFallbackWorkflow,
)


async def start_lead_workflow(
    client: Client,
    req: LeadWorkflowInput,
    *,
    task_queue: str = "tlp-workflows",
    workflow_id: str = "",
) -> str:
    """Start a ``LeadToQuoteToContractWorkflow`` execution and return its workflow ID."""
    wf_id = workflow_id.strip() or f"lead-{uuid.uuid4().hex[:12]}"
    handle = await client.start_workflow(
        LeadToQuoteToContractWorkflow.run,
        req,
        id=wf_id,
        task_queue=task_queue,
    )
    return handle.id


async def query_lead_state(client: Client, workflow_id: str) -> LeadWorkflowState:
    """Query the current ``LeadWorkflowState`` of a running or completed lead workflow."""
    wf_id = workflow_id.strip()
    if not wf_id:
        raise ValueError("workflow_id must be a non-empty string")
    handle = client.get_workflow_handle(wf_id)
    state = await handle.query(LeadToQuoteToContractWorkflow.get_state)
    if isinstance(state, LeadWorkflowState):
        return state
    return LeadWorkflowState.model_validate(state)


async def start_draft_posting_workflow(
    client: Client,
    req: DraftPostingInput,
    *,
    task_queue: str = "tlp-workflows",
) -> str:
    """Start a durable ``DraftPostingWorkflow`` execution for an approved draft."""
    wf_id = f"post-{req.draft_id}"
    handle = await client.start_workflow(
        DraftPostingWorkflow.run,
        req,
        id=wf_id,
        task_queue=task_queue,
    )
    return handle.id


async def start_timesheet_fallback_workflow(
    client: Client,
    req: TimesheetFallbackInput,
    *,
    task_queue: str = "tlp-workflows",
) -> str:
    """Start a durable ``TimesheetBrowserFallbackWorkflow`` execution for an approved timesheet draft."""
    wf_id = f"timesheet-{req.draft_id}"
    handle = await client.start_workflow(
        TimesheetBrowserFallbackWorkflow.run,
        req,
        id=wf_id,
        task_queue=task_queue,
    )
    return handle.id


__all__ = [
    "query_lead_state",
    "start_draft_posting_workflow",
    "start_lead_workflow",
    "start_timesheet_fallback_workflow",
]
