from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from livekit.agents.llm.decisions import (
    ChoiceResult,
    DecisionResponse,
    ProbabilityResult,
)
from livekit.agents.voice.amd import AMDCategory
from tlp_core.models import JobRecordModel
from tlp_core.office import Office
from tlp_core.surreal_store import SurrealStore
from tlp_livekit_agent import telephony
from tlp_livekit_agent.triage import triage_pending


async def test_decisions_and_fallback():
    db = SurrealStore()
    for text in ("Please send an invoice", "Call me"):
        db.create_draft("inbox", {"body": text}, "")
    model = AsyncMock()
    model.evaluate.side_effect = [
        DecisionResponse(results={"route": ChoiceResult(value="billing")}),
        DecisionResponse(
            results={"urgent": ProbabilityResult(value=0.8), "clear": ProbabilityResult(value=0.9)}
        ),
        TimeoutError(),
    ]
    ids = await triage_pending(db, model)
    assert len(ids) == 2
    assert {(r["payload"]["route"], r["payload"]["priority"]) for r in db.drafts_of_type("triage")} == {
        ("billing", "urgent"),
        ("office", "manual"),
    }
    assert not await triage_pending(db, model)
    assert model.evaluate.await_count == 3
    db.close()


@pytest.mark.parametrize("category", [AMDCategory.HUMAN, AMDCategory.MACHINE_VM])
async def test_dial_claim_and_amd(monkeypatch, category):
    db = SurrealStore()
    actor, phone = "+14165550111", "+14165550112"
    db.upsert_worker(actor, "Test", role="dispatcher")
    db.upsert_job(JobRecordModel(job_number="A", customer_phone_e164=phone))
    draft = Office(db, actor).contact("A", "callback", "Visit", "ref")
    api = AsyncMock()
    detector = MagicMock()
    detector.return_value.__aenter__.return_value.execute.return_value = SimpleNamespace(
        category=category
    )
    monkeypatch.setattr(telephony, "AMD", detector)

    async def call():
        return await telephony.dial_callback(
            db,
            draft["draft_id"],
            draft["content_hash"],
            api=api,
            room="dedicated",
            session=object(),
            consent_check=lambda *_: True,
            env={"TLP_LIVEKIT_OUTBOUND_TRUNK_ID": "ST_1", "TLP_ENABLE_CALLBACKS": "1"},
        )

    with pytest.raises(PermissionError):
        await call()
    db.transition_draft(
        draft["draft_id"], expected_content_hash=draft["content_hash"], actor=actor, new_state="approved"
    )
    db.block_number(phone)
    with pytest.raises(PermissionError):
        await call()
    db.unblock_number(phone)
    outcome = await call()
    assert outcome == ("human" if category == AMDCategory.HUMAN else "voicemail")
    assert api.room.remove_participant.await_count == int(outcome != "human")
    with pytest.raises(PermissionError):
        await call()
    api.sip.create_sip_participant.assert_awaited_once()
    assert api.sip.create_sip_participant.await_args.args[0].sip_call_to == phone
    db.close()
