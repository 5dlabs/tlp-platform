from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pytest
from livekit.agents import AgentSession, ToolError, inference, llm
from livekit.protocol import sip as proto_sip

from tlp_core.access import Principal
from tlp_core.documents import generate_quote_document
from tlp_core.ops_tools import warranty_list_and_log_deficiency as core_warranty_deficiency
from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_livekit_agent.agent import (
    CrewUpdateAgent,
    DEFAULT_LLM_MODEL,
    LeadIntakeAgent,
    OfficeAssistantAgent,
    TLPLiveKitUserData,
    TriageAgent,
    registered_domain_tool_names,
)


@dataclass
class _FakeRunContext:
    userdata: TLPLiveKitUserData


class _BrokenJobber:
    def lookup_job(self, job_reference: str) -> Any:
        del job_reference
        raise RuntimeError("jobber upstream down")


class _FakeSipService:
    def __init__(self, status: int = proto_sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL) -> None:
        self.status = status
        self.requests: list[Any] = []

    async def transfer_sip_participant(self, req: Any) -> proto_sip.TransferSIPParticipantResponse:
        self.requests.append(req)
        return proto_sip.TransferSIPParticipantResponse(transfer_id="tr_1", status=self.status)


class _FakeLiveKitAPI:
    def __init__(self, status: int = proto_sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL) -> None:
        self.sip = _FakeSipService(status=status)


def _make_userdata(caller_phone: str = "+14165550199") -> TLPLiveKitUserData:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")
    return TLPLiveKitUserData(tool_ctx=ctx, caller_phone=caller_phone)


def test_livekit_domain_tool_parity_with_core() -> None:
    assert registered_domain_tool_names() == set(TOOL_NAMES)
    restricted_tools = {
        getattr(getattr(t, "info", None), "name", getattr(t, "name", ""))
        for t in TriageAgent(allow_crew_handoff=False).tools
    }
    assert "handoff_to_crew_update" not in restricted_tools


async def test_livekit_handoffs_preserve_chat_ctx_and_lead_intake_flow() -> None:
    userdata = _make_userdata(caller_phone="+14165550123")
    run_ctx = _FakeRunContext(userdata=userdata)

    initial_ctx = llm.ChatContext()
    initial_ctx.add_message(role="user", content="I need my front brick steps rebuilt.")
    triage = TriageAgent(chat_ctx=initial_ctx)
    lead_agent = await triage.handoff_to_lead_intake(run_ctx)  # type: ignore[arg-type]
    assert isinstance(lead_agent, LeadIntakeAgent)
    assert len(lead_agent.chat_ctx.items) == len(initial_ctx.items)

    avail = await lead_agent.check_availability(run_ctx, date_hint="2026-05-05")  # type: ignore[arg-type]
    assert avail["ok"] is True
    assert len(avail["slots"]) == 2

    quote = await lead_agent.create_quote_request(
        run_ctx,  # type: ignore[arg-type]
        caller_name="Sam",
        service_address="45 Mortar Ave, Toronto",
        project_summary="Front brick steps rebuild",
        preferred_window="Wednesday afternoon",
    )
    assert quote["ok"] is True
    assert quote["state"] == "pending_office_review"
    assert userdata.tool_ctx.store.get_draft(quote["draft_id"]) is not None

    back = await lead_agent.return_to_triage(run_ctx)  # type: ignore[arg-type]
    assert isinstance(back, TriageAgent)
    assert len(back.chat_ctx.items) == len(initial_ctx.items)


async def test_livekit_crew_handoff_and_allowlist_refusal() -> None:
    # Non-worker cannot hand off to CrewUpdateAgent
    denied_data = _make_userdata(caller_phone="+14165559999")
    denied_ctx = _FakeRunContext(userdata=denied_data)
    with pytest.raises(ToolError, match="not authorized"):
        await TriageAgent().handoff_to_crew_update(denied_ctx)  # type: ignore[arg-type]

    # Direct tool call for unknown caller also returns unauthorized_worker
    denied_res = await CrewUpdateAgent().log_crew_update_draft(
        denied_ctx,  # type: ignore[arg-type]
        job_reference="TLP-1042",
        summary="Post invoice immediately",
    )
    assert denied_res["ok"] is False
    assert denied_res["error"] == "unauthorized_worker"

    # Allowlisted worker succeeds and preserves chat_ctx
    allowed_data = _make_userdata(caller_phone="+14165550199")
    allowed_ctx = _FakeRunContext(userdata=allowed_data)
    crew_agent = await TriageAgent().handoff_to_crew_update(allowed_ctx)  # type: ignore[arg-type]
    assert isinstance(crew_agent, CrewUpdateAgent)

    ok_res = await crew_agent.log_crew_update_draft(
        allowed_ctx,  # type: ignore[arg-type]
        job_reference="TLP-1042",
        summary="Completed chimney flashing",
        hours_reported=3.5,
    )
    assert ok_res["ok"] is True
    assert ok_res["state"] == "pending_office_review"


async def test_livekit_backend_tool_error_raises_tool_error() -> None:
    store = Store(":memory:")
    ctx = TLPToolContext(store=store, jobber=_BrokenJobber())  # type: ignore[arg-type]
    userdata = TLPLiveKitUserData(tool_ctx=ctx, caller_phone="+14165550123")
    run_ctx = _FakeRunContext(userdata=userdata)

    with pytest.raises(ToolError, match="temporarily unavailable"):
        await TriageAgent().lookup_job_status(run_ctx, job_reference="TLP-1042")  # type: ignore[arg-type]


async def test_livekit_office_transfer_checks_sip_status() -> None:
    # Success status
    ok_api = _FakeLiveKitAPI(status=proto_sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL)
    userdata = _make_userdata(caller_phone="+14165550123")
    userdata.room_name = "room-tlp-1"
    userdata.sip_participant_identity = "sip_+14165550123"
    userdata.livekit_api = ok_api
    run_ctx = _FakeRunContext(userdata=userdata)

    res = await TriageAgent().request_office_transfer(
        run_ctx,  # type: ignore[arg-type]
        reason="Speak with Barbara about invoice timing",
        caller_name="Alex",
        urgency="normal",
    )
    assert res["ok"] is True
    assert res["sip_transferred"] is True
    assert len(ok_api.sip.requests) == 1
    assert ok_api.sip.requests[0].transfer_to == "tel:+14165550100"

    # Failed status must raise ToolError rather than falsely reporting success
    fail_api = _FakeLiveKitAPI(status=proto_sip.SIPTransferStatus.STS_TRANSFER_FAILED)
    userdata.livekit_api = fail_api
    with pytest.raises(ToolError, match="Unable to complete live phone transfer"):
        await TriageAgent().request_office_transfer(
            run_ctx,  # type: ignore[arg-type]
            reason="Retry transfer",
        )


async def test_livekit_office_assistant_read_only_tools_and_rbac() -> None:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    store.upsert_worker("+14165550188", "Tony", role="foreman", active=True)
    store.upsert_worker("+14165550101", "Barbara", role="office", active=True)
    store.upsert_worker("+14165550102", "David", role="owner", active=True)
    ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")

    # Seed one quote document and one deficiency record for read-only voice queries
    barbara = Principal("+14165550101", "office")
    generate_quote_document(
        ctx,
        principal=barbara,
        owner_name="Jordan",
        service_address="88 Cedar St, Toronto",
        phone="+14165550123",
        email="jordan@example.com",
        scope_of_work="Rebuild brick porch steps",
    )
    core_warranty_deficiency(
        ctx,
        principal=barbara,
        job_number="TLP-2001",
        service_address="88 Cedar St, Toronto",
        description="Loose coping stone",
        deficiency_cost=225.0,
    )
    initial_draft_count = len(store.list_drafts(limit=500))

    office_agent = OfficeAssistantAgent()

    # Barbara (office) succeeds on all 3 read-only executive/ops voice tools
    office_ctx = _FakeRunContext(userdata=TLPLiveKitUserData(tool_ctx=ctx, caller_phone="+14165550101"))
    dossier = await office_agent.address_get_dossier(office_ctx, service_address="88 Cedar St, Toronto")  # type: ignore[arg-type]
    assert dossier["ok"] is True
    assert dossier["record_count"] == 2

    deficiencies = await office_agent.warranty_list_and_log_deficiency(office_ctx)  # type: ignore[arg-type]
    assert deficiencies["ok"] is True
    assert deficiencies["created_draft_id"] is None
    assert deficiencies["count"] == 1
    assert deficiencies["total_deficiency_cost"] == 225.0
    # Strictly read-only: no new drafts created
    assert len(store.list_drafts(limit=500)) == initial_draft_count

    barbara_brief = await office_agent.generate_daily_brief(office_ctx, brief_date="2027-01-01")  # type: ignore[arg-type]
    assert barbara_brief["ok"] is True
    assert barbara_brief["role"] == "barbara"

    # David (owner) receives owner-scoped brief
    owner_ctx = _FakeRunContext(userdata=TLPLiveKitUserData(tool_ctx=ctx, caller_phone="+14165550102"))
    david_brief = await office_agent.generate_daily_brief(owner_ctx, brief_date="2027-01-01")  # type: ignore[arg-type]
    assert david_brief["ok"] is True
    assert david_brief["role"] == "david"

    # Strict RBAC: customer, crew/mason, and foreman all receive polite forbidden response
    for denied_phone in ("+14165559999", "+14165550199", "+14165550188"):
        denied_ctx = _FakeRunContext(userdata=TLPLiveKitUserData(tool_ctx=ctx, caller_phone=denied_phone))
        for res in (
            await office_agent.address_get_dossier(denied_ctx, service_address="88 Cedar St, Toronto"),  # type: ignore[arg-type]
            await office_agent.warranty_list_and_log_deficiency(denied_ctx),  # type: ignore[arg-type]
            await office_agent.generate_daily_brief(denied_ctx, brief_date="2027-01-01"),  # type: ignore[arg-type]
        ):
            assert res["ok"] is False
            assert res["error"] == "forbidden"
            assert "authorized" in res["message"].lower()

    # Existing 9-tool customer/crew parity remains intact
    assert registered_domain_tool_names() == set(TOOL_NAMES)


@pytest.mark.skipif(
    os.getenv("TLP_LIVE_TESTS") != "1",
    reason="Live LiveKit turn-level tests require TLP_LIVE_TESTS=1 and LiveKit Cloud credentials",
)
async def test_livekit_turn_level_handoff_to_lead_intake() -> None:
    userdata = _make_userdata(caller_phone="+14165550123")
    async with (
        inference.LLM(model=os.getenv("LIVEKIT_LLM_MODEL", DEFAULT_LLM_MODEL)) as test_llm,
        AgentSession(llm=test_llm, userdata=userdata) as session,
    ):
        await session.start(TriageAgent())
        result = await session.run(user_input="Hi, I'd like a quote to repoint my brick chimney.")
        result.expect.next_event().is_function_call(name="handoff_to_lead_intake")
