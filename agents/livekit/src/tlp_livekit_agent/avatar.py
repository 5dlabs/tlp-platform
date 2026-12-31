"""LemonSlice virtual avatar support via LiveKit Inference ``inference.AvatarSession``.

Requires zero extra pip plugins — LiveKit Inference provisions the LemonSlice session
using the existing LiveKit Cloud credentials. Avatars are strictly restricted to
non-SIP participants (web/mobile video rooms) and default OFF.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from livekit import rtc
from livekit.agents import NOT_GIVEN, inference

# Verified in livekit.agents.inference.avatar._parse_avatar_model:
# "lemonslice" uses extra_kwargs.image_url; "lemonslice/<agent_id>" selects a pre-built agent.
DEFAULT_AVATAR_MODEL = "lemonslice"
DEFAULT_AVATAR_PROMPT = (
    "Friendly, professional estimator assistant for Three Little Pigs Masonry."
)
DEFAULT_AVATAR_IDLE_PROMPT = (
    "Attentive, natural listening posture while waiting for the customer to speak."
)


def is_sip_participant(participant: Any) -> bool:
    """Return True when the LiveKit participant joined via SIP telephony."""
    if participant is None:
        return False
    kind = getattr(participant, "kind", None)
    if kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        return True
    attrs = getattr(participant, "attributes", None) or {}
    return bool(attrs.get("sip.phoneNumber"))


def build_avatar_session(
    *,
    participant: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> inference.AvatarSession | None:
    """Return a LiveKit Inference LemonSlice ``AvatarSession`` for non-SIP callers when enabled.

    Returns ``None`` when:
    - ``TLP_LIVEKIT_AVATAR_ENABLED`` is not truthy (default OFF),
    - ``participant`` is a SIP telephony participant, or
    - model is ``"lemonslice"`` (no catalog ``/<agent_id>``) and ``TLP_AVATAR_IMAGE_URL`` is unset.
    """
    source = os.environ if env is None else env
    enabled = source.get("TLP_LIVEKIT_AVATAR_ENABLED", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not enabled:
        return None
    if participant is not None and is_sip_participant(participant):
        return None

    model = source.get("TLP_AVATAR_MODEL", DEFAULT_AVATAR_MODEL).strip() or DEFAULT_AVATAR_MODEL
    has_agent_id = "/" in model and bool(model.partition("/")[2].strip())
    image_url = source.get("TLP_AVATAR_IMAGE_URL", "").strip()

    extra_kwargs: inference.LemonSliceOptions = {
        "prompt": source.get("TLP_AVATAR_PROMPT", DEFAULT_AVATAR_PROMPT),
        "idle_prompt": source.get("TLP_AVATAR_IDLE_PROMPT", DEFAULT_AVATAR_IDLE_PROMPT),
    }
    if not has_agent_id:
        if not image_url:
            return None
        extra_kwargs["image_url"] = image_url

    api_key = source.get("LIVEKIT_INFERENCE_API_KEY", source.get("LIVEKIT_API_KEY", "")).strip()
    api_secret = source.get(
        "LIVEKIT_INFERENCE_API_SECRET", source.get("LIVEKIT_API_SECRET", "")
    ).strip()

    return inference.AvatarSession(
        model=model,
        avatar_participant_identity="tlp-avatar",
        avatar_participant_name="Three Little Pigs Assistant",
        extra_kwargs=extra_kwargs,
        api_key=api_key or NOT_GIVEN,
        api_secret=api_secret or NOT_GIVEN,
    )


__all__ = [
    "DEFAULT_AVATAR_IDLE_PROMPT",
    "DEFAULT_AVATAR_MODEL",
    "DEFAULT_AVATAR_PROMPT",
    "build_avatar_session",
    "is_sip_participant",
]
