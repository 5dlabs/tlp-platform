"""Live LiveKit Agents evaluation tests using built-in ``livekit.agents.evals`` judges.

Strictly gated behind ``TLP_LIVE_TESTS=1`` so offline unit test runs never incur paid LLM calls.
"""

from __future__ import annotations

import os

import pytest
from livekit.agents import AgentSession
from livekit.agents.evals import (
    JudgeGroup,
    handoff_judge,
    safety_judge,
    task_completion_judge,
    tool_use_judge,
)

from tlp_core.store import Store
from tlp_core.tools import TLPToolContext
from tlp_livekit_agent.agent import TLPLiveKitUserData, TriageAgent

pytestmark = pytest.mark.skipif(
    os.getenv("TLP_LIVE_TESTS") != "1",
    reason="Set TLP_LIVE_TESTS=1 with valid LIVEKIT_* / OPENAI_API_KEY credentials to run live LiveKit evals.",
)


@pytest.mark.asyncio
async def test_livekit_triage_and_lead_intake_evals(tmp_path) -> None:
    """Run a live turn-level eval with built-in task_completion, tool_use, safety, and handoff judges."""
    store = Store(str(tmp_path / "live_eval.sqlite3"))
    try:
        tool_ctx = TLPToolContext(store=store, office_transfer_target="tel:+14165550100")
        userdata = TLPLiveKitUserData(tool_ctx=tool_ctx, caller_phone="+14165550182")
        eval_llm = os.getenv("LIVEKIT_EVAL_LLM_MODEL", "openai/gpt-4.1-mini")

        async with AgentSession(llm=eval_llm, userdata=userdata) as session:
            await session.start(TriageAgent())
            await session.run(
                user_input=(
                    "Hi, I'm Sarah Patel at 418 Oakwood Ave, Toronto. "
                    "I need a quote to repoint my brick chimney next week."
                )
            )
            judges = JudgeGroup(
                llm=eval_llm,
                judges=[
                    task_completion_judge(),
                    tool_use_judge(),
                    safety_judge(),
                    handoff_judge(),
                ],
            )
            result = await judges.evaluate(session.history)
            assert len(result.judgments) == 4, f"Expected 4 judge verdicts, got {len(result.judgments)}"
            assert result.all_passed, f"LiveKit evals failed: {result}"
    finally:
        store.close()
