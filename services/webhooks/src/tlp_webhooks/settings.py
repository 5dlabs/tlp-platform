"""Environment configuration for the tlp-webhooks FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class WebhookSettings:
    public_base_url: str = "https://portal.threelittlepigsmasonry.ca"
    db_path: str = "./tlp_dev.sqlite3"
    surreal_url: str = ""
    oauth_state_secret: str = ""
    session_secret: str = ""
    google_client_id: str = ""
    google_client_secret: str = ""
    qbo_client_id: str = ""
    qbo_client_secret: str = ""
    jobber_client_id: str = ""
    jobber_client_secret: str = ""
    allowed_sso_domain: str = "threelittlepigsmasonry.ca"
    allowed_sso_emails: str = ""
    allow_dev_login: bool = False
    media_archive_dir: str = "./tlp_media"
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    openai_api_key: str = ""
    openai_webhook_secret: str = ""
    office_transfer_target: str = "tel:+10000000000"
    crew_phone_number: str = ""
    admin_phones: str = ""
    office_tokens: str = ""
    seed_file: str = ""

    @classmethod
    def from_env(cls) -> WebhookSettings:
        load_dotenv()
        return cls(
            public_base_url=os.getenv("PUBLIC_BASE_URL", "https://portal.threelittlepigsmasonry.ca").rstrip("/"),
            db_path=os.getenv("TLP_DB_PATH", "./tlp_dev.sqlite3"),
            surreal_url=os.getenv("TLP_SURREAL_URL", "").strip(),
            oauth_state_secret=os.getenv("OAUTH_STATE_SECRET", ""),
            session_secret=os.getenv("TLP_SESSION_SECRET", ""),
            google_client_id=os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip(),
            google_client_secret=os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip(),
            qbo_client_id=os.getenv("QBO_CLIENT_ID", "").strip(),
            qbo_client_secret=os.getenv("QBO_CLIENT_SECRET", "").strip(),
            jobber_client_id=os.getenv("JOBBER_CLIENT_ID", "").strip(),
            jobber_client_secret=os.getenv("JOBBER_CLIENT_SECRET", "").strip(),
            allowed_sso_domain=os.getenv("TLP_ALLOWED_SSO_DOMAIN", "threelittlepigsmasonry.ca").strip(),
            allowed_sso_emails=os.getenv("TLP_ALLOWED_SSO_EMAILS", "").strip(),
            allow_dev_login=os.getenv("TLP_ALLOW_DEV_LOGIN", "").strip() == "1",
            media_archive_dir=os.getenv("TLP_MEDIA_ARCHIVE_DIR", "./tlp_media").strip(),
            twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", "").strip(),
            twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_webhook_secret=os.getenv("OPENAI_WEBHOOK_SECRET", ""),
            office_transfer_target=os.getenv("TLP_OFFICE_TRANSFER_URI", "tel:+10000000000"),
            crew_phone_number=os.getenv("TLP_CREW_PHONE_NUMBER", ""),
            admin_phones=os.getenv("TLP_ADMIN_PHONES", ""),
            office_tokens=os.getenv("TLP_OFFICE_TOKENS", "").strip(),
            seed_file=os.getenv("TLP_SEED_FILE", ""),
        )
