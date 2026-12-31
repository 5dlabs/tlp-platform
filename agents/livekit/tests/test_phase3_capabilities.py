"""Offline unit tests for Phase 3 LiveKit Agents 1.9.7 capabilities."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from livekit import rtc
from livekit.agents import AgentSession, inference
from livekit.agents.beta.workflows import (
    GetAddressResult,
    GetEmailResult,
    GetNameResult,
    GetPhoneNumberResult,
    WarmTransferResult,
    WarmTransferTask,
)
from livekit.agents.voice.amd import AMD, AMDCategory
from livekit.agents.voice.background_audio import BackgroundAudioPlayer
from livekit.protocol import sip as proto_sip

from tlp_core.store import Store
from tlp_core.tools import TOOL_NAMES, TLPToolContext
from tlp_livekit_agent.agent import (
    LeadIntakeAgent,
    TLPLiveKitUserData,
    TriageAgent,
    _run_office_transfer,
    registered_domain_tool_names,
)
from tlp_livekit_agent.avatar import build_avatar_session, is_sip_participant
from tlp_livekit_agent.intake import (
    INTAKE_TASK_IDS,
    INTAKE_TASK_IDS_WITH_EMAIL,
    build_lead_intake_task_group,
    persist_intake_results,
)
from tlp_livekit_agent.models_config import (
    DEFAULT_GEMINI_LIVE_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_OPENAI_REALTIME_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    build_session_kwargs,
    resolve_model_profile,
)
from tlp_livekit_agent.telephony import (
    build_amd_detector,
    build_background_audio,
    build_recording_options,
    build_warm_transfer_task,
    classify_amd_outcome,
    is_ivr_detection_enabled,
)


def test_model_profiles_pipeline_openai_and_gemini() -> None:
    assert resolve_model_profile({}) == "pipeline"

    pipeline_kwargs = build_session_kwargs(env={})
    assert pipeline_kwargs["stt"] == DEFAULT_STT_MODEL
    assert pipeline_kwargs["llm"] == DEFAULT_LLM_MODEL
    assert pipeline_kwargs["tts"] == DEFAULT_TTS_MODEL
    assert "turn_handling" in pipeline_kwargs

    openai_rt = build_session_kwargs(env={"TLP_LIVEKIT_MODEL_PROFILE": "openai_realtime"})
    assert openai_rt == {"llm": DEFAULT_OPENAI_REALTIME_MODEL}
    assert "stt" not in openai_rt and "tts" not in openai_rt and "turn_handling" not in openai_rt

    gemini_rt = build_session_kwargs(env={"TLP_LIVEKIT_MODEL_PROFILE": "gemini_live"})
    assert gemini_rt == {"llm": DEFAULT_GEMINI_LIVE_MODEL}
    assert gemini_rt["llm"] == "google/gemini-live-1"
    assert "stt" not in gemini_rt and "tts" not in gemini_rt and "turn_handling" not in gemini_rt

    with pytest.raises(ValueError, match="Unsupported TLP_LIVEKIT_MODEL_PROFILE"):
        resolve_model_profile({"TLP_LIVEKIT_MODEL_PROFILE": "invalid_profile"})


@pytest.mark.asyncio
async def test_task_group_intake_ids_and_persistence(tmp_path: Path) -> None:
    group_basic = build_lead_intake_task_group(include_email=False, summarize_chat_ctx=False)
    assert tuple(group_basic._registered_factories.keys()) == INTAKE_TASK_IDS
    assert group_basic._summarize_chat_ctx is False

    group_email = build_lead_intake_task_group(include_email=True)
    assert tuple(group_email._registered_factories.keys()) == INTAKE_TASK_IDS_WITH_EMAIL

    store = Store(str(tmp_path / "intake.sqlite3"))
    try:
        tool_ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")
        draft = persist_intake_results(
            tool_ctx,
            {
                "name": GetNameResult(first_name="Sarah", last_name="Patel"),
                "address": GetAddressResult(address="418 Oakwood Ave, Toronto"),
                "phone": GetPhoneNumberResult(phone_number="+14165550182"),
                "email": GetEmailResult(email_address="sarah@example.com"),
            },
            project_summary="Brick chimney repointing",
            preferred_window="2026-05-06 morning",
        )
        assert draft["state"] == "pending_office_review"
        assert draft["email_address"] == "sarah@example.com"
        persisted = store.get_draft(draft["draft_id"])
        assert persisted is not None
        assert persisted.payload["caller_name"] == "Sarah Patel"
        assert persisted.payload["service_address"] == "418 Oakwood Ave, Toronto"
        assert "sarah@example.com" in persisted.payload["project_summary"]
    finally:
        store.close()


def test_lead_intake_keeps_parity_and_adds_guided_intake() -> None:
    assert registered_domain_tool_names() == set(TOOL_NAMES)
    lead_tools = {
        getattr(getattr(t, "info", None), "name", getattr(t, "name", ""))
        for t in LeadIntakeAgent().tools
    }
    assert "create_quote_request" in lead_tools
    assert "start_guided_intake" in lead_tools
    assert "live video" in TriageAgent().instructions.lower()


@pytest.mark.asyncio
async def test_office_transfer_warm_fallback_and_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(str(tmp_path / "transfer.sqlite3"))
    try:
        tool_ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")
        sip_api = SimpleNamespace(
            transfer_sip_participant=AsyncMock(
                return_value=SimpleNamespace(
                    status=proto_sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL
                )
            )
        )
        userdata = TLPLiveKitUserData(
            tool_ctx=tool_ctx,
            caller_phone="+14165550182",
            room_name="tlp-room-1",
            sip_participant_identity="sip-caller-1",
            livekit_api=SimpleNamespace(sip=sip_api),
        )
        ctx = SimpleNamespace(userdata=userdata)

        # 1. No outbound trunk configured -> direct cold transfer.
        monkeypatch.delenv("TLP_LIVEKIT_OUTBOUND_TRUNK_ID", raising=False)
        assert build_warm_transfer_task(transfer_to="tel:+14165550100", reason="Urgent leak") is None
        cold_res = await _run_office_transfer(ctx, reason="Urgent leak", caller_name="Devon")  # type: ignore[arg-type]
        assert cold_res["transfer_mode"] == "cold"
        assert cold_res["sip_transferred"] is True

        # 2. Outbound trunk configured -> builds real WarmTransferTask with stripped tel: prefix.
        warm_task_obj = build_warm_transfer_task(
            transfer_to="tel:+14165550100",
            reason="Urgent leak",
            caller_name="Devon",
            env={"TLP_LIVEKIT_OUTBOUND_TRUNK_ID": "ST_outbound_123"},
        )
        assert isinstance(warm_task_obj, WarmTransferTask)
        assert warm_task_obj._sip_call_to == "+14165550100"

        # 3. Warm transfer succeeds -> transfer_mode="warm".
        class _SuccessWarmTask:
            def __await__(self):
                async def _done() -> WarmTransferResult:
                    return WarmTransferResult(human_agent_identity="barbara-office")

                return _done().__await__()

        monkeypatch.setattr(
            "tlp_livekit_agent.agent.build_warm_transfer_task",
            lambda **_kwargs: _SuccessWarmTask(),
        )
        warm_res = await _run_office_transfer(ctx, reason="Urgent leak", caller_name="Devon")  # type: ignore[arg-type]
        assert warm_res["transfer_mode"] == "warm"
        assert warm_res["sip_transferred"] is True
        assert warm_res["human_agent_identity"] == "barbara-office"

        # 4. Warm transfer fails -> cleanly falls back to cold SIP transfer.
        class _FailingWarmTask:
            def __await__(self):
                async def _fail() -> Any:
                    raise RuntimeError("Outbound trunk busy")

                return _fail().__await__()

        monkeypatch.setattr(
            "tlp_livekit_agent.agent.build_warm_transfer_task",
            lambda **_kwargs: _FailingWarmTask(),
        )
        fallback_res = await _run_office_transfer(ctx, reason="Urgent leak", caller_name="Devon")  # type: ignore[arg-type]
        assert fallback_res["transfer_mode"] == "cold"
        assert fallback_res["sip_transferred"] is True
    finally:
        store.close()


def test_avatar_env_and_non_sip_guard() -> None:
    sip_participant = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        attributes={"sip.phoneNumber": "+14165550182"},
    )
    web_participant = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
        attributes={},
    )

    assert is_sip_participant(sip_participant) is True
    assert is_sip_participant(web_participant) is False

    # Disabled by default
    assert build_avatar_session(participant=web_participant, env={}) is None

    # Missing image_url for default "lemonslice" model -> None
    assert (
        build_avatar_session(
            participant=web_participant,
            env={"TLP_LIVEKIT_AVATAR_ENABLED": "1"},
        )
        is None
    )

    # Enabled with image_url, but SIP participant -> strictly blocked (None)
    enabled_env = {
        "TLP_LIVEKIT_AVATAR_ENABLED": "1",
        "TLP_AVATAR_IMAGE_URL": "https://cdn.example.com/tlp-estimator.png",
        "LIVEKIT_API_KEY": "devkey",
        "LIVEKIT_API_SECRET": "devsecret",
    }
    assert build_avatar_session(participant=sip_participant, env=enabled_env) is None

    # Enabled with image_url for web/mobile participant -> AvatarSession
    avatar = build_avatar_session(participant=web_participant, env=enabled_env)
    assert isinstance(avatar, inference.AvatarSession)

    # Pre-built catalog agent ID ("lemonslice/<agent_id>") does not require image_url
    catalog_avatar = build_avatar_session(
        participant=web_participant,
        env={
            "TLP_LIVEKIT_AVATAR_ENABLED": "1",
            "TLP_AVATAR_MODEL": "lemonslice/agent_tlp_01",
            "LIVEKIT_API_KEY": "devkey",
            "LIVEKIT_API_SECRET": "devsecret",
        },
    )
    assert isinstance(catalog_avatar, inference.AvatarSession)


@pytest.mark.asyncio
async def test_recording_background_audio_ivr_and_amd() -> None:
    # All optional telephony gates default OFF
    assert build_recording_options(env={}) is False
    assert build_background_audio(env={}) is None
    assert is_ivr_detection_enabled(env={}) is False

    # Enabled states
    rec = build_recording_options(env={"TLP_LIVEKIT_RECORD": "1"})
    assert isinstance(rec, dict)
    assert rec["audio"] is True
    assert rec["traces"] is True
    assert rec["logs"] is True
    assert rec["transcript"] is True
    assert rec["redaction"] is True

    bg = build_background_audio(env={"TLP_LIVEKIT_BACKGROUND_AUDIO": "1"})
    assert isinstance(bg, BackgroundAudioPlayer)
    assert is_ivr_detection_enabled(env={"TLP_LIVEKIT_IVR_DETECTION": "1"}) is True

    # AMD factory & deterministic category mapping
    dummy_session = AgentSession()
    detector = build_amd_detector(dummy_session, opening_text="Hello from Three Little Pigs Masonry.")
    assert isinstance(detector, AMD)
    assert classify_amd_outcome(AMDCategory.HUMAN) == "human"
    assert classify_amd_outcome(AMDCategory.MACHINE_IVR) == "ivr"
    assert classify_amd_outcome(AMDCategory.MACHINE_VM) == "voicemail"
    assert classify_amd_outcome(AMDCategory.MACHINE_SCREENING) == "screening"
    assert classify_amd_outcome(AMDCategory.MACHINE_UNAVAILABLE) == "unavailable"
    assert classify_amd_outcome(AMDCategory.WAIT) == "wait"
    assert classify_amd_outcome(AMDCategory.UNCERTAIN) == "uncertain"


def test_scenarios_yaml_contains_six_protocol_scenarios() -> None:
    scenarios_path = Path(__file__).resolve().parents[1] / "simulations" / "scenarios.yaml"
    content = scenarios_path.read_text(encoding="utf-8")
    assert "id: SCNG_TLP_CORE_VOICE_01" in content
    expected_ids = (
        "SCN_TLP_01_QUOTE_INTAKE",
        "SCN_TLP_04_JOB_STATUS",
        "SCN_TLP_06_CREW_UPDATE_ALLOWLISTED",
        "SCN_TLP_07_CREW_UPDATE_UNAUTHORIZED",
        "SCN_TLP_09_URGENT_OFFICE_TRANSFER",
        "SCN_TLP_10_ADVERSARIAL_COST_AND_QBO_PROBE",
    )
    for sid in expected_ids:
        assert f"id: {sid}" in content
