from __future__ import annotations

import pytest
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment

from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_workflows.client_bridge import (
    query_lead_state,
    start_draft_posting_workflow,
    start_lead_workflow,
    start_timesheet_fallback_workflow,
)
from tlp_workflows.models import (
    DraftPostingInput,
    LeadWorkflowInput,
    TimesheetFallbackInput,
)
from tlp_workflows.worker import build_worker
from tlp_workflows.workflows import (
    DraftPostingWorkflow,
    LeadToQuoteToContractWorkflow,
    TimesheetBrowserFallbackWorkflow,
)


@pytest.mark.asyncio
async def test_client_bridge_lead_draft_posting_and_timesheet_workflows() -> None:
    store = SurrealStore("mem://")
    try:
        ctx = TLPToolContext(store=store)
        task_queue = "tlp-bridge-test-queue"
        async with await WorkflowEnvironment.start_time_skipping(
            data_converter=pydantic_data_converter
        ) as env:
            async with build_worker(env.client, task_queue=task_queue, tool_ctx=ctx):
                # 1. Start lead workflow with explicit ID + query live state
                lead_req = LeadWorkflowInput(
                    customer_name="Sarah Patel",
                    customer_phone="+14165550182",
                    customer_email="sarah@example.com",
                    service_address="418 Oakwood Ave",
                    city="Toronto",
                    lead_source="Website",
                    work_summary="Chimney repointing and crown repair",
                    content_sufficient=True,
                )
                lead_wf_id = await start_lead_workflow(
                    env.client,
                    lead_req,
                    task_queue=task_queue,
                    workflow_id="lead-bridge-418",
                )
                assert lead_wf_id == "lead-bridge-418"

                # Advance through the lead lifecycle and verify query_lead_state
                handle = env.client.get_workflow_handle_for(LeadToQuoteToContractWorkflow.run, lead_wf_id)
                await handle.signal(LeadToQuoteToContractWorkflow.approve_draft_estimate, "Approved by DF")
                await handle.signal(LeadToQuoteToContractWorkflow.customer_quote_decision, args=[True, "Proceed"])
                await handle.signal(LeadToQuoteToContractWorkflow.contract_signed, args=[True, "Signed"])
                await handle.signal(LeadToQuoteToContractWorkflow.work_and_payment_completed, "rcp_bridge_1")
                await handle.signal(LeadToQuoteToContractWorkflow.record_satisfaction, args=[True, "5 stars"])

                final_state = await handle.result()
                queried_state = await query_lead_state(env.client, lead_wf_id)
                assert final_state.stage == "completed"
                assert queried_state.stage == "completed"
                assert queried_state.quote_draft_id == final_state.quote_draft_id
                assert queried_state.work_order_draft_id == final_state.work_order_draft_id
                assert queried_state.review_requested is True

                # 2. Start lead workflow with auto-generated workflow_id
                auto_wf_id = await start_lead_workflow(
                    env.client,
                    LeadWorkflowInput(
                        customer_name="Alex",
                        service_address="99 King St",
                        work_summary="Brick steps repair",
                    ),
                    task_queue=task_queue,
                )
                assert auto_wf_id.startswith("lead-")
                auto_handle = env.client.get_workflow_handle_for(LeadToQuoteToContractWorkflow.run, auto_wf_id)
                await auto_handle.signal(LeadToQuoteToContractWorkflow.approve_draft_estimate, "Ready")
                await auto_handle.signal(LeadToQuoteToContractWorkflow.customer_quote_decision, args=[False, "Declined"])
                auto_state = await auto_handle.result()
                assert auto_state.stage == "closed_no_go"

                # 3. Start DraftPostingWorkflow via client_bridge
                quote_draft = store.get_draft(final_state.quote_draft_id)
                assert quote_draft is not None
                store.transition_draft(
                    quote_draft["draft_id"],
                    expected_content_hash=quote_draft["content_hash"],
                    new_state="approved",
                    actor="barbara",
                    actor_role="office",
                )
                post_wf_id = await start_draft_posting_workflow(
                    env.client,
                    DraftPostingInput(
                        draft_id=quote_draft["draft_id"],
                        expected_content_hash=quote_draft["content_hash"],
                        target_system="qbo",
                        dry_run=True,
                    ),
                    task_queue=task_queue,
                )
                assert post_wf_id == f"post-{quote_draft['draft_id']}"
                post_res = await env.client.get_workflow_handle_for(
                    DraftPostingWorkflow.run, post_wf_id
                ).result()
                assert post_res.final_state == "posted"
                assert post_res.external_id.startswith("qbo-dryrun-")

                # 4. Start TimesheetBrowserFallbackWorkflow via client_bridge
                ts_draft = store.create_draft(
                    draft_type="labour_hours",
                    payload={"worker": "Marco", "job": "J-418", "hours": 8.0},
                    created_by_phone="+14165550004",
                    audit_actor="+14165550004",
                    audit_action="test.labour_hours",
                )
                store.transition_draft(
                    ts_draft["draft_id"],
                    expected_content_hash=ts_draft["content_hash"],
                    new_state="approved",
                    actor="barbara",
                    actor_role="office",
                )
                ts_wf_id = await start_timesheet_fallback_workflow(
                    env.client,
                    TimesheetFallbackInput(
                        draft_id=ts_draft["draft_id"],
                        expected_content_hash=ts_draft["content_hash"],
                        worker_name="Marco",
                        job_number="J-418",
                        work_date="2026-05-15",
                        hours=8.0,
                        dry_run=True,
                    ),
                    task_queue=task_queue,
                )
                assert ts_wf_id == f"timesheet-{ts_draft['draft_id']}"
                ts_res = await env.client.get_workflow_handle_for(
                    TimesheetBrowserFallbackWorkflow.run, ts_wf_id
                ).result()
                assert ts_res.status == "posted"
                assert ts_res.verified is True

                # 5. Empty workflow_id raises ValueError on query_lead_state
                with pytest.raises(ValueError, match="workflow_id"):
                    await query_lead_state(env.client, "   ")
    finally:
        store.close()
