"""Environment configuration for the tlp-webhooks FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class WebhookSettings:
    public_base_url: str = "https://tlp-dev.5dlabs.ai"
    db_path: str = ":memory:"
    oauth_state_secret: str = ""
    twilio_auth_token: str = ""
    openai_api_key: str = ""
    openai_webhook_secret: str = ""
    office_transfer_target: str = "tel:+10000000000"

    @classmethod
    def from_env(cls) -> WebhookSettings:
        return cls(
            public_base_url=os.getenv("PUBLIC_BASE_URL", "https://tlp-dev.5dlabs.ai").rstrip("/"),
            db_path=os.getenv("TLP_DB_PATH", ":memory:"),
            oauth_state_secret=os.getenv("OAUTH_STATE_SECRET", ""),
            twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_webhook_secret=os.getenv("OPENAI_WEBHOOK_SECRET", ""),
            office_transfer_target=os.getenv("TLP_OFFICE_TRANSFER_URI", "tel:+10000000000"),
        )
