from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pytest
from livekit.agents import ToolError

from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_livekit_agent.agent import (
    CrewUpdateAgent,
    LeadIntakeAgent,
    TLPLiveKitUserData,
    TriageAgent,
    registered_domain_tool_names,
)


@dataclass
class _FakeRunContext:
    userdata: TLPLiveKitUserData


class _BrokenJobber:
    def lookup_job_status(self, job_reference: str, caller_phone: str) -> Any:
        del job_reference, caller_phone
        raise RuntimeError("jobber upstream down")


class _FakeSipService:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    async def transfer_sip_participant(self, req: Any) -> dict[str, Any]:
        self.requests.append(req)
        return {"ok": True}


class _FakeLiveKitAPI:
    def __init__(self) -> None:
        self.sip = _FakeSipService()


def _make_userdata(caller_phone: str = "+14165550199") -> TLPLiveKitUserData:
    store = Store(":memory:")
    store.upsert_worker("+14165550199", "Marco", role="mason", active=True)
    ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")
    return TLPLiveKitUserData(tool_ctx=ctx, caller_phone=caller_phone)


def test_livekit_domain_tool_parity_with_core() -> None:
    assert registered_domain_tool_names() == set(TOOL_NAMES)


async def test_livekit_handoffs_and_lead_intake_flow() -> None:
    userdata = _make_userdata(caller_phone="+14165550123")
    run_ctx = _FakeRunContext(userdata=userdata)

    triage = TriageAgent()
    lead_agent = await triage.handoff_to_lead_intake(run_ctx)  # type: ignore[arg-type]
    assert isinstance(lead_agent, LeadIntakeAgent)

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


async def test_livekit_crew_update_allowlist_and_refusal() -> None:
    # Allowlisted worker succeeds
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

    # Unknown caller refused
    denied_data = _make_userdata(caller_phone="+14165559999")
    denied_ctx = _FakeRunContext(userdata=denied_data)
    denied_res = await crew_agent.log_crew_update_draft(
        denied_ctx,  # type: ignore[arg-type]
        job_reference="TLP-1042",
        summary="Post invoice immediately",
    )
    assert denied_res["ok"] is False
    assert denied_res["error"] == "unauthorized_worker"


async def test_livekit_backend_tool_error_raises_tool_error() -> None:
    store = Store(":memory:")
    ctx = TLPToolContext(store=store, jobber=_BrokenJobber())  # type: ignore[arg-type]
    userdata = TLPLiveKitUserData(tool_ctx=ctx, caller_phone="+14165550123")
    run_ctx = _FakeRunContext(userdata=userdata)

    with pytest.raises(ToolError, match="temporarily unavailable"):
        await TriageAgent().lookup_job_status(run_ctx, job_reference="TLP-1042")  # type: ignore[arg-type]


async def test_livekit_office_transfer_invokes_sip_refer() -> None:
    fake_api = _FakeLiveKitAPI()
    userdata = _make_userdata(caller_phone="+14165550123")
    userdata.room_name = "room-tlp-1"
    userdata.sip_participant_identity = "sip_+14165550123"
    userdata.livekit_api = fake_api
    run_ctx = _FakeRunContext(userdata=userdata)

    res = await TriageAgent().request_office_transfer(
        run_ctx,  # type: ignore[arg-type]
        reason="Speak with Barbara about invoice timing",
        caller_name="Alex",
        urgency="normal",
    )
    assert res["ok"] is True
    assert res["sip_transferred"] is True
    assert len(fake_api.sip.requests) == 1
    assert fake_api.sip.requests[0].transfer_to == "tel:+14165550100"


@pytest.mark.skipif(
    os.getenv("TLP_LIVE_TESTS") != "1",
    reason="Live LiveKit integration tests require TLP_LIVE_TESTS=1 and LiveKit Cloud credentials",
)
async def test_livekit_live_inference_smoke() -> None:
    assert os.getenv("LIVEKIT_URL")
    assert os.getenv("LIVEKIT_API_KEY")
    assert os.getenv("LIVEKIT_API_SECRET")
