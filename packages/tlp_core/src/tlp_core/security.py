"""Webhook signature verification, OAuth state signing, and input size guards."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence

MAX_WEBHOOK_BYTES = 1024 * 1024  # 1 MiB


class PayloadTooLargeError(ValueError):
    """Raised when an incoming webhook body exceeds MAX_WEBHOOK_BYTES."""


def normalize_phone_e164(raw: str) -> str:
    """Normalize a phone string into compact E.164 form (+1XXXXXXXXXX for 10/11-digit NA)."""
    if not raw:
        return ""
    stripped = re.sub(r"(?i)\s*(?:ext\.?|x|#)\s*\d+\s*$", "", raw.strip())
    digits = re.sub(r"\D", "", stripped)
    if not digits:
        return ""
    if stripped.startswith("+"):
        if 8 <= len(digits) <= 15:
            return f"+{digits}"
        return ""
    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    return ""


def check_raw_body_size(body: bytes, max_bytes: int = MAX_WEBHOOK_BYTES) -> None:
    if len(body) > max_bytes:
        raise PayloadTooLargeError(f"Webhook body size {len(body)} exceeds limit {max_bytes}")


def compute_twilio_signature(
    url: str,
    params: Mapping[str, str] | Sequence[tuple[str, str]],
    auth_token: str,
) -> str:
    """Compute Twilio's X-Twilio-Signature (HMAC-SHA1 over URL + sorted keys and unique sorted values)."""
    grouped: dict[str, set[str]] = defaultdict(set)
    if isinstance(params, Mapping):
        for key, value in params.items():
            grouped[str(key)].add(str(value))
    else:
        for key, value in params:
            grouped[str(key)].add(str(value))

    parts = [url]
    for key in sorted(grouped.keys()):
        for value in sorted(grouped[key]):
            parts.append(f"{key}{value}")

    payload = "".join(parts)
    digest = hmac.new(auth_token.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("ascii")


def verify_twilio_signature(
    url: str,
    params: Mapping[str, str] | Sequence[tuple[str, str]],
    signature: str | None,
    auth_token: str,
) -> bool:
    """Constant-time verification for Twilio's X-Twilio-Signature header (byte-safe for non-ASCII)."""
    if not signature or not auth_token or not url:
        return False
    expected = compute_twilio_signature(url, params, auth_token)
    return hmac.compare_digest(expected.encode("utf-8"), signature.strip().encode("utf-8"))


def sign_oauth_state(
    provider: str,
    secret: str,
    ttl_seconds: int = 600,
    now: int | None = None,
) -> str:
    """Generate a signed, expiring OAuth state token using HMAC-SHA256."""
    if not provider or not secret:
        raise ValueError("provider and secret must be non-empty")
    issued_at = int(time.time()) if now is None else int(now)
    expires_at = issued_at + ttl_seconds
    nonce = secrets.token_urlsafe(12)
    message = f"{provider}.{expires_at}.{nonce}"
    sig = hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{message}.{sig}"


def verify_oauth_state(
    state: str | None,
    expected_provider: str,
    secret: str,
    now: int | None = None,
) -> bool:
    """Verify an HMAC-SHA256 OAuth state token's signature, provider binding, and expiry (byte-safe)."""
    if not state or not expected_provider or not secret:
        return False
    parts = state.split(".")
    if len(parts) != 4:
        return False
    provider, expires_raw, nonce, provided_sig = parts
    if provider != expected_provider or not nonce:
        return False
    try:
        expires_at = int(expires_raw)
    except ValueError:
        return False
    current_ts = int(time.time()) if now is None else int(now)
    if current_ts > expires_at:
        return False
    message = f"{provider}.{expires_raw}.{nonce}"
    expected_sig = hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_sig.encode("utf-8"), provided_sig.encode("utf-8"))
