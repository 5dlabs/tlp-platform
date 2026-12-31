from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pytest
from livekit.agents import AgentSession, ToolError, inference, llm
from livekit.protocol import sip as proto_sip

from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_livekit_agent.agent import (
    CrewUpdateAgent,
    DEFAULT_LLM_MODEL,
    LeadIntakeAgent,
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


async def test_return_to_triage_rechecks_worker():
    ctx = _FakeRunContext(_make_userdata(caller_phone="+14165550123"))
    agent = await LeadIntakeAgent().return_to_triage(ctx)
    assert "handoff_to_crew_update" not in {t.info.name for t in agent.tools}


def test_room_video_and_store(monkeypatch):
    from tlp_livekit_agent.agent import _open_store, _room_options
    from tlp_core.surreal_store import SurrealStore

    assert _room_options(True).get_video_input_options() is None
    assert _room_options(False).get_video_input_options() is not None
    monkeypatch.setenv("TLP_SURREAL_URL", "mem://")
    store = _open_store()
    assert isinstance(store, SurrealStore)
    store.close()
