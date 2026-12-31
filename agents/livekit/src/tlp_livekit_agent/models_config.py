"""Multi-model profile configuration for Contender A (LiveKit Agents 1.9.7).

Supports three LiveKit Inference profiles selected via ``TLP_LIVEKIT_MODEL_PROFILE``:
- ``pipeline`` (default): STT (deepgram/nova-3) + LLM (openai/gpt-4.1-mini) + TTS (cartesia/sonic-3) + TurnDetector
- ``openai_realtime``: Speech-to-speech ``openai/gpt-realtime-2.1`` via LiveKit Inference
- ``gemini_live``: Speech-to-speech ``google/gemini-live-1`` via LiveKit Inference
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

from livekit.agents import TurnHandlingOptions, inference

ModelProfile = Literal["pipeline", "openai_realtime", "gemini_live"]

VALID_MODEL_PROFILES: tuple[ModelProfile, ...] = (
    "pipeline",
    "openai_realtime",
    "gemini_live",
)

# Verified against installed livekit-agents==1.9.7 inference literals.
DEFAULT_STT_MODEL = "deepgram/nova-3"
DEFAULT_LLM_MODEL = "openai/gpt-4.1-mini"
DEFAULT_TTS_MODEL = "cartesia/sonic-3"
DEFAULT_OPENAI_REALTIME_MODEL = "openai/gpt-realtime-2.1"
DEFAULT_GEMINI_LIVE_MODEL = "google/gemini-live-1"


def resolve_model_profile(env: Mapping[str, str] | None = None) -> ModelProfile:
    """Resolve and validate ``TLP_LIVEKIT_MODEL_PROFILE`` (defaults to ``pipeline``)."""
    source = os.environ if env is None else env
    raw = source.get("TLP_LIVEKIT_MODEL_PROFILE", "pipeline").strip().lower() or "pipeline"
    if raw not in VALID_MODEL_PROFILES:
        allowed = ", ".join(VALID_MODEL_PROFILES)
        raise ValueError(f"Unsupported TLP_LIVEKIT_MODEL_PROFILE={raw!r}; expected one of: {allowed}")
    return raw  # type: ignore[return-value]


def build_session_kwargs(
    profile: ModelProfile | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return ``AgentSession`` model kwargs for the active LiveKit profile.

    Realtime profiles (``openai_realtime`` and ``gemini_live``) omit ``stt``, ``tts``,
    and ``turn_handling=TurnDetector()`` because speech-to-speech models handle
    audio framing and turn detection natively.
    """
    source = os.environ if env is None else env
    active_profile = resolve_model_profile(source) if profile is None else profile

    if active_profile == "pipeline":
        return {
            "stt": source.get("LIVEKIT_STT_MODEL", DEFAULT_STT_MODEL),
            "llm": source.get("LIVEKIT_LLM_MODEL", DEFAULT_LLM_MODEL),
            "tts": source.get("LIVEKIT_TTS_MODEL", DEFAULT_TTS_MODEL),
            "turn_handling": TurnHandlingOptions(
                turn_detection=inference.TurnDetector(),
            ),
        }

    if active_profile == "openai_realtime":
        return {
            "llm": source.get("LIVEKIT_OPENAI_REALTIME_MODEL", DEFAULT_OPENAI_REALTIME_MODEL),
        }

    if active_profile == "gemini_live":
        return {
            "llm": source.get("LIVEKIT_GEMINI_LIVE_MODEL", DEFAULT_GEMINI_LIVE_MODEL),
        }

    raise ValueError(f"Unsupported model profile: {active_profile!r}")


__all__ = [
    "DEFAULT_GEMINI_LIVE_MODEL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_OPENAI_REALTIME_MODEL",
    "DEFAULT_STT_MODEL",
    "DEFAULT_TTS_MODEL",
    "ModelProfile",
    "VALID_MODEL_PROFILES",
    "build_session_kwargs",
    "resolve_model_profile",
]
