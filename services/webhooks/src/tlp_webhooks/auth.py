"""Google Workspace SSO, signed HttpOnly session cookies, and CSRF protection for TLP Office Web UI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlencode

import httpx
from fastapi import Request, Response

from tlp_core.access import Role

SESSION_COOKIE_NAME = "tlp_session"
DEFAULT_SESSION_TTL_SECONDS = 8 * 3600

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

WEB_UI_ROLES: frozenset[str] = frozenset({"owner", "office", "foreman", "admin"})
OFFICE_DECISION_ROLES: frozenset[str] = frozenset({"office", "owner", "admin"})


@dataclass(frozen=True)
class SessionUser:
    """Verified operator session decoded from a signed HttpOnly cookie."""

    email: str
    name: str
    role: Role
    csrf_token: str
    exp: int


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes | None:
    if not data:
        return None
    padding = "=" * (-len(data) % 4)
    try:
        return base64.urlsafe_b64decode((data + padding).encode("ascii"))
    except Exception:
        return None


def _sign_bytes(payload_b64: str, secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        payload_b64.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def create_session_token(
    *,
    email: str,
    name: str,
    role: Role,
    secret: str,
    ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
    csrf_token: str | None = None,
    now: int | None = None,
) -> tuple[SessionUser, str]:
    """Create a signed session payload and return ``(SessionUser, cookie_token)``."""
    clean_secret = secret.strip()
    if not clean_secret:
        raise ValueError("session_secret must be non-empty")
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        raise ValueError("A valid email address is required")
    clean_role = role.strip().lower()
    if clean_role not in WEB_UI_ROLES:
        raise ValueError(f"Unsupported web UI role: {role!r}")
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive")

    current_ts = int(time.time()) if now is None else int(now)
    exp = current_ts + int(ttl_seconds)
    token_csrf = (csrf_token or secrets.token_urlsafe(24)).strip()
    display_name = name.strip() or clean_email.split("@", 1)[0]

    payload = {
        "email": clean_email,
        "name": display_name,
        "role": clean_role,
        "csrf_token": token_csrf,
        "exp": exp,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url_encode(raw)
    sig = _sign_bytes(payload_b64, clean_secret)
    user = SessionUser(
        email=clean_email,
        name=display_name,
        role=cast(Role, clean_role),
        csrf_token=token_csrf,
        exp=exp,
    )
    return user, f"{payload_b64}.{sig}"


def verify_session_token(
    token: str | None,
    *,
    secret: str,
    now: int | None = None,
) -> SessionUser | None:
    """Verify HMAC-SHA256 signature and expiry of a session cookie token."""
    clean_secret = secret.strip()
    if not token or not clean_secret or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, provided_sig = parts
    if not payload_b64 or not provided_sig:
        return None
    expected_sig = _sign_bytes(payload_b64, clean_secret)
    if not hmac.compare_digest(expected_sig.encode("utf-8"), provided_sig.encode("utf-8")):
        return None

    raw = _b64url_decode(payload_b64)
    if raw is None:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    email = str(data.get("email", "")).strip().lower()
    name = str(data.get("name", "")).strip()
    role = str(data.get("role", "")).strip().lower()
    csrf_token = str(data.get("csrf_token", "")).strip()
    exp_raw = data.get("exp")
    if not email or "@" not in email or role not in WEB_UI_ROLES or not csrf_token:
        return None
    if not isinstance(exp_raw, int) or isinstance(exp_raw, bool):
        return None
    current_ts = int(time.time()) if now is None else int(now)
    if current_ts > exp_raw:
        return None
    return SessionUser(
        email=email,
        name=name or email.split("@", 1)[0],
        role=cast(Role, role),
        csrf_token=csrf_token,
        exp=exp_raw,
    )


def verify_csrf_token(session: SessionUser | None, submitted_token: str | None) -> bool:
    """Constant-time CSRF token verification against the authenticated session."""
    if session is None or not session.csrf_token or not submitted_token:
        return False
    return hmac.compare_digest(
        session.csrf_token.encode("utf-8"),
        submitted_token.strip().encode("utf-8"),
    )


def is_https_request(request: Request, public_base_url: str = "") -> bool:
    """Determine whether cookies should carry the Secure attribute."""
    if public_base_url.strip().lower().startswith("https://"):
        return True
    forwarded = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    if forwarded == "https":
        return True
    return request.url.scheme.lower() == "https"


def set_session_cookie(
    response: Response,
    token: str,
    *,
    secure: bool = True,
    max_age: int = DEFAULT_SESSION_TTL_SECONDS,
    cookie_name: str = SESSION_COOKIE_NAME,
) -> None:
    """Attach the signed HttpOnly session cookie to a FastAPI response."""
    response.set_cookie(
        key=cookie_name,
        value=token,
        max_age=max_age,
        path="/app",
        httponly=True,
        secure=secure,
        samesite="lax",
    )


def clear_session_cookie(
    response: Response,
    *,
    secure: bool = True,
    cookie_name: str = SESSION_COOKIE_NAME,
) -> None:
    """Expire and remove the signed HttpOnly session cookie."""
    response.delete_cookie(
        key=cookie_name,
        path="/app",
        httponly=True,
        secure=secure,
        samesite="lax",
    )


def build_google_auth_url(
    client_id: str,
    redirect_uri: str,
    state: str,
    *,
    hosted_domain: str = "",
) -> str:
    """Build a Google OAuth2 authorization URL for Workspace SSO."""
    if not client_id.strip():
        raise ValueError("google_client_id must be non-empty")
    if not redirect_uri.strip():
        raise ValueError("redirect_uri must be non-empty")
    if not state.strip():
        raise ValueError("state must be non-empty")
    params: dict[str, str] = {
        "client_id": client_id.strip(),
        "redirect_uri": redirect_uri.strip(),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state.strip(),
        "access_type": "online",
        "prompt": "select_account",
    }
    if hosted_domain.strip():
        params["hd"] = hosted_domain.strip().lower()
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


def resolve_workspace_role(
    email: str,
    *,
    allowed_domain: str = "threelittlepigsmasonry.ca",
    allowed_emails: frozenset[str] = frozenset(),
    email_verified: bool = True,
    role_overrides: Mapping[str, Role] | None = None,
    store: Any = None,
) -> Role | None:
    """Verify a Workspace email against allowlists/domain and map it to a TLP web role."""
    if not email_verified:
        return None
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        return None
    local_part, domain = clean_email.rsplit("@", 1)
    if not local_part or not domain:
        return None

    normalized_allowed_emails = {e.strip().lower() for e in allowed_emails if e.strip()}
    normalized_domain = allowed_domain.strip().lower()

    is_explicitly_allowed = clean_email in normalized_allowed_emails
    is_domain_allowed = bool(normalized_domain) and domain == normalized_domain
    if not (is_explicitly_allowed or is_domain_allowed):
        return None

    if role_overrides:
        for override_email, override_role in role_overrides.items():
            if override_email.strip().lower() == clean_email and override_role in WEB_UI_ROLES:
                return override_role

    if store is not None and hasattr(store, "list_workers"):
        try:
            for worker in store.list_workers(include_inactive=False):
                worker_email = str(getattr(worker, "email", "")).strip().lower()
                if worker_email == clean_email:
                    worker_role = str(getattr(worker, "role", "")).strip().lower()
                    if worker_role in WEB_UI_ROLES:
                        return cast(Role, worker_role)
        except Exception:
            pass

    if local_part in {"david", "owner"}:
        return "owner"
    if local_part in {"admin", "it", "ops-admin"}:
        return "admin"
    if local_part in {"foreman", "field", "crew"}:
        return "foreman"
    return "office"


async def exchange_google_code(
    code: str,
    *,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
) -> dict[str, Any]:
    """Exchange a Google OAuth2 authorization code for verified user profile fields."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        token_resp = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        token_resp.raise_for_status()
        token_data = token_resp.json()
        access_token = str(token_data.get("access_token", "")).strip()
        if not access_token:
            raise ValueError("Google token response missing access_token")

        userinfo_resp = await client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        userinfo_resp.raise_for_status()
        profile = userinfo_resp.json()
    return {
        "email": str(profile.get("email", "")).strip().lower(),
        "name": str(profile.get("name", "")).strip(),
        "email_verified": bool(profile.get("email_verified", False)),
    }


def create_dev_preview_session(
    *,
    allow_dev_login: bool,
    secret: str,
    email: str = "barbara@threelittlepigsmasonry.ca",
    name: str = "TLP Office (Dev Preview)",
    role: Role = "office",
    ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
) -> tuple[SessionUser, str]:
    """Issue a local dev-preview session ONLY when explicitly enabled via ``allow_dev_login=True``."""
    if not allow_dev_login:
        raise PermissionError("Dev-preview login is disabled")
    return create_session_token(
        email=email,
        name=name,
        role=role,
        secret=secret,
        ttl_seconds=ttl_seconds,
    )


__all__ = [
    "DEFAULT_SESSION_TTL_SECONDS",
    "GOOGLE_AUTH_URL",
    "GOOGLE_TOKEN_URL",
    "GOOGLE_USERINFO_URL",
    "OFFICE_DECISION_ROLES",
    "SESSION_COOKIE_NAME",
    "SessionUser",
    "WEB_UI_ROLES",
    "build_google_auth_url",
    "clear_session_cookie",
    "create_dev_preview_session",
    "create_session_token",
    "exchange_google_code",
    "is_https_request",
    "resolve_workspace_role",
    "set_session_cookie",
    "verify_csrf_token",
    "verify_session_token",
]
