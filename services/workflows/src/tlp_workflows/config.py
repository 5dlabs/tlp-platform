"""Temporal Cloud & self-hosted Temporal connection settings for tlp-workflows."""

from __future__ import annotations

from dataclasses import dataclass
import os

from dotenv import load_dotenv
from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter


@dataclass(frozen=True)
class TemporalSettings:
    """Connection config supporting both Temporal Cloud (API key + TLS) and self-hosted Temporal."""

    address: str = "localhost:7233"
    namespace: str = "default"
    api_key: str = ""
    task_queue: str = "tlp-workflows"
    tls: bool = False

    @property
    def use_tls(self) -> bool:
        """Temporal Cloud API keys always require TLS."""
        return self.tls or bool(self.api_key)

    @property
    def is_cloud(self) -> bool:
        return bool(self.api_key)

    @classmethod
    def from_env(cls) -> TemporalSettings:
        load_dotenv()
        api_key = os.getenv("TEMPORAL_API_KEY", "").strip()
        tls_env = os.getenv("TEMPORAL_TLS", "").strip().lower() in {"1", "true", "yes"}
        return cls(
            address=os.getenv("TEMPORAL_ADDRESS", "localhost:7233").strip() or "localhost:7233",
            namespace=os.getenv("TEMPORAL_NAMESPACE", "default").strip() or "default",
            api_key=api_key,
            task_queue=os.getenv("TEMPORAL_TASK_QUEUE", "tlp-workflows").strip() or "tlp-workflows",
            tls=tls_env or bool(api_key),
        )


async def connect_temporal_client(settings: TemporalSettings | None = None) -> Client:
    """Connect a Temporal Client configured with Pydantic v2 serialization."""
    cfg = settings or TemporalSettings.from_env()
    return await Client.connect(
        cfg.address,
        namespace=cfg.namespace,
        api_key=cfg.api_key or None,
        tls=cfg.use_tls,
        data_converter=pydantic_data_converter,
    )


__all__ = ["TemporalSettings", "connect_temporal_client"]
