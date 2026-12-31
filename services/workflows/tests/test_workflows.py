from __future__ import annotations

import pytest
from temporalio.testing import WorkflowEnvironment
from temporalio.contrib.pydantic import pydantic_data_converter

from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_workflows.config import TemporalSettings
from tlp_workflows.models import (
    DraftPostingInput,
    HoldbackArChaserInput,
    LeadWorkflowInput,
    PreDispatchBriefInput,
    TimesheetFallbackInput,
)
from tlp_workflows.worker import build_worker
from tlp_workflows.workflows import (
    DraftPostingWorkflow,
    HoldbackAndArChaserWorkflow,
    LeadToQuoteToContractWorkflow,
    PreDispatchAndDailyBriefWorkflow,
    TimesheetBrowserFallbackWorkflow,
)


def test_temporal_settings_cloud_auto_enables_tls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEMPORAL_ADDRESS", "us-west-2.aws.api.temporal.io:7233")
    monkeypatch.setenv("TEMPORAL_NAMESPACE", "tlp-dev.abc12")
    monkeypatch.setenv("TEMPORAL_API_KEY", "tmprl-secret-key")
    monkeypatch.delenv("TEMPORAL_TLS", raising=False)

    cfg = TemporalSettings.from_env()
    assert cfg.address == "us-west-2.aws.api.temporal.io:7233"
    assert cfg.namespace == "tlp-dev.abc12"
    assert cfg.is_cloud is True
    assert cfg.use_tls is True

    monkeypatch.delenv("TEMPORAL_API_KEY", raising=False)
    monkeypatch.setenv("TEMPORAL_ADDRESS", "temporal-frontend.temporal.svc:7233")
    local_cfg = TemporalSettings.from_env()
    assert local_cfg.is_cloud is False
    assert local_cfg.use_tls is False


@pytest.mark.asyncio
async def test_lead_to_quote_to_contract_and_draft_posting_workflows() -> None:
    store = SurrealStore("mem://")
    try:
        ctx = TLPToolContext(store=store)
        async with await WorkflowEnvironment.start_time_skipping(
            data_converter=pydantic_data_converter
        ) as env:
            task_queue = "tlp-test-queue"
            async with build_worker(env.client, task_queue=task_queue, tool_ctx=ctx):
                # 1. Full 4-stage LeadToQuoteToContractWorkflow happy path (with missing info + F/U timer)
                lead_in = LeadWorkflowInput(
                    customer_name="Sarah Patel",
                    customer_phone="+14165550182",
                    customer_email="sarah@example.com",
                    service_address="418 Oakwood Ave",
                    city="Toronto",
                    lead_source="Google Ads",
                    work_summary="Chimney repointing and crown repair",
                    content_sufficient=False,
                    follow_up_delay_hours=24,
                )
                handle = await env.client.start_workflow(
                    LeadToQuoteToContractWorkflow.run,
                    lead_in,
                    id="lead-418-oakwood",
                    task_queue=task_queue,
                )
                await handle.signal(LeadToQuoteToContractWorkflow.submit_additional_info, "Sent 3 chimney photos")
                await handle.signal(LeadToQuoteToContractWorkflow.approve_draft_estimate, "DF priced $2,850")
                await handle.signal(LeadToQuoteToContractWorkflow.customer_quote_decision, args=[True, "Approved"])
                await handle.signal(LeadToQuoteToContractWorkflow.contract_signed, args=[True, "Signed PDF"])
                await handle.signal(LeadToQuoteToContractWorkflow.work_and_payment_completed, "rcp_001")
                await handle.signal(LeadToQuoteToContractWorkflow.record_satisfaction, args=[True, "5 stars"])

                final_state = await handle.result()
                assert final_state.stage == "completed"
                assert final_state.quote_draft_id.startswith("drf_")
                assert final_state.work_order_draft_id.startswith("drf_")
                assert final_state.review_requested is True
                assert final_state.receipt_draft_id == "rcp_001"

                # 2. Declined quote branch -> closed_no_go + social follow-up
                decline_handle = await env.client.start_workflow(
                    LeadToQuoteToContractWorkflow.run,
                    LeadWorkflowInput(
                        customer_name="Alex",
                        service_address="99 King St",
                        work_summary="Brick steps repair",
                    ),
                    id="lead-99-king",
                    task_queue=task_queue,
                )
                await decline_handle.signal(LeadToQuoteToContractWorkflow.approve_draft_estimate, "Ready")
                await decline_handle.signal(LeadToQuoteToContractWorkflow.customer_quote_decision, args=[False, "Too pricey"])
                declined_state = await decline_handle.result()
                assert declined_state.stage == "closed_no_go"
                assert declined_state.social_follow_requested is True

                # 3. Durable DraftPostingWorkflow: approved -> posting -> posted as system_worker
                draft = store.get_draft(final_state.quote_draft_id)
                assert draft is not None
                store.transition_draft(
                    draft["draft_id"],
                    expected_content_hash=draft["content_hash"],
                    new_state="approved",
                    actor="barbara",
                    actor_role="office",
                )
                post_res = await env.client.execute_workflow(
                    DraftPostingWorkflow.run,
                    DraftPostingInput(
                        draft_id=draft["draft_id"],
                        expected_content_hash=draft["content_hash"],
                        target_system="qbo",
                        dry_run=True,
                    ),
                    id=f"post-{draft['draft_id']}",
                    task_queue=task_queue,
                )
                assert post_res.final_state == "posted"
                assert post_res.external_id.startswith("qbo-dryrun-")
                assert store.get_draft(draft["draft_id"])["state"] == "posted"  # type: ignore[index]

                # 4. TimesheetBrowserFallbackWorkflow: happy path + dedup + MFA escalation
                ts_draft = store.create_draft(
                    draft_type="crew_hours",
                    payload={"worker": "Marco", "job": "J-418", "hours": 8.0},
                    created_by_phone="+14165550004",
                    audit_actor="+14165550004",
                    audit_action="test.crew_hours",
                )
                store.transition_draft(
                    ts_draft["draft_id"],
                    expected_content_hash=ts_draft["content_hash"],
                    new_state="approved",
                    actor="barbara",
                    actor_role="office",
                )
                ts_in = TimesheetFallbackInput(
                    draft_id=ts_draft["draft_id"],
                    expected_content_hash=ts_draft["content_hash"],
                    worker_name="Marco",
                    job_number="J-418",
                    work_date="2026-05-15",
                    hours=8.0,
                    dry_run=True,
                )
                ts_res = await env.client.execute_workflow(
                    TimesheetBrowserFallbackWorkflow.run,
                    ts_in,
                    id=f"ts-happy-{ts_draft['draft_id']}",
                    task_queue=task_queue,
                )
                assert ts_res.status == "posted"
                assert ts_res.verified is True
                assert store.get_draft(ts_draft["draft_id"])["state"] == "posted"  # type: ignore[index]

                # Re-running on already-posted draft skips duplicate submission
                ts_dup = await env.client.execute_workflow(
                    TimesheetBrowserFallbackWorkflow.run,
                    ts_in,
                    id=f"ts-dup-{ts_draft['draft_id']}",
                    task_queue=task_queue,
                )
                assert ts_dup.status == "already_posted"

                # MFA escalation path: pauses for operator_resolved signal, then verifies & posts
                mfa_draft = store.create_draft(
                    draft_type="crew_hours",
                    payload={"worker": "Luis", "job": "J-419", "hours": 7.5},
                    created_by_phone="+14165550004",
                    audit_actor="+14165550004",
                    audit_action="test.crew_hours",
                )
                store.transition_draft(
                    mfa_draft["draft_id"],
                    expected_content_hash=mfa_draft["content_hash"],
                    new_state="approved",
                    actor="barbara",
                    actor_role="office",
                )
                mfa_handle = await env.client.start_workflow(
                    TimesheetBrowserFallbackWorkflow.run,
                    TimesheetFallbackInput(
                        draft_id=mfa_draft["draft_id"],
                        expected_content_hash=mfa_draft["content_hash"],
                        worker_name="Luis",
                        job_number="J-419",
                        work_date="2026-05-15",
                        hours=7.5,
                        dry_run=True,
                        simulate_mfa_challenge=True,
                    ),
                    id=f"ts-mfa-{mfa_draft['draft_id']}",
                    task_queue=task_queue,
                )
                await mfa_handle.signal(
                    TimesheetBrowserFallbackWorkflow.operator_resolved,
                    args=[True, "Completed Jobber MFA and verified entry"],
                )
                mfa_res = await mfa_handle.result()
                assert mfa_res.status == "posted"
                assert mfa_res.human_intervened is True
                assert store.get_draft(mfa_draft["draft_id"])["state"] == "posted"  # type: ignore[index]

                # 5. PreDispatchAndDailyBriefWorkflow
                pd_res = await env.client.execute_workflow(
                    PreDispatchAndDailyBriefWorkflow.run,
                    PreDispatchBriefInput(
                        upcoming_jobs=[
                            {
                                "job_number": "J-500",
                                "service_address": "500 Bloor St",
                                "hours_until_start": 36,
                                "contract_signed": True,
                                "deposit_received": False,
                                "materials_confirmed": True,
                                "bin_confirmed": True,
                                "subcontractor_assigned": True,
                            }
                        ]
                    ),
                    id="predispatch-daily-test",
                    task_queue=task_queue,
                )
                assert pd_res.blocked_count == 1
                assert pd_res.blocked_job_numbers == ["J-500"]
                assert set(pd_res.brief_roles_generated) == {"foreman", "office", "owner"}

                # 6. HoldbackAndArChaserWorkflow (draft-only reminders)
                ar_res = await env.client.execute_workflow(
                    HoldbackAndArChaserWorkflow.run,
                    HoldbackArChaserInput(
                        as_of_date="2026-05-15",
                        holdbacks=[
                            {
                                "job_number": "J-10",
                                "customer_name": "Condo A",
                                "amount": 4000.0,
                                "release_date": "2026-05-10",
                            }
                        ],
                        invoices=[
                            {
                                "invoice_number": "INV-900",
                                "customer_email": "sarah@example.com",
                                "balance_due": 1200.0,
                                "days_overdue": 14,
                                "status": "overdue",
                            }
                        ],
                    ),
                    id="holdback-ar-test",
                    task_queue=task_queue,
                )
                assert ar_res.total_held == 4000.0
                assert ar_res.releasable_holdback_count == 1
                assert ar_res.overdue_invoice_count == 1
                assert len(ar_res.staged_reminder_draft_ids) == 1
    finally:
        store.close()
