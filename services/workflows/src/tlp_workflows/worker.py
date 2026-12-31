"""Temporal Worker entrypoint for Three Little Pigs Masonry durable workflows."""

from __future__ import annotations

import asyncio
import logging
import os

from temporalio.worker import Worker

from tlp_core.store import Store
from tlp_core.surreal_store import SurrealStore
from tlp_core.tools import TLPToolContext
from tlp_workflows.activities import TLPActivities, activity_list
from tlp_workflows.config import TemporalSettings, connect_temporal_client
from tlp_workflows.workflows import (
    DraftPostingWorkflow,
    HoldbackAndArChaserWorkflow,
    LeadToQuoteToContractWorkflow,
    PreDispatchAndDailyBriefWorkflow,
    TimesheetBrowserFallbackWorkflow,
)

logger = logging.getLogger("tlp_workflows")


def build_worker(client: object, *, task_queue: str, tool_ctx: TLPToolContext) -> Worker:
    """Assemble the Temporal Worker with TLP workflows and store-bound activities."""
    activities = TLPActivities(tool_ctx)
    return Worker(
        client,  # type: ignore[arg-type]
        task_queue=task_queue,
        workflows=[
            LeadToQuoteToContractWorkflow,
            DraftPostingWorkflow,
            TimesheetBrowserFallbackWorkflow,
            PreDispatchAndDailyBriefWorkflow,
            HoldbackAndArChaserWorkflow,
        ],
        activities=activity_list(activities),
    )


async def run_worker(
    settings: TemporalSettings | None = None,
    tool_ctx: TLPToolContext | None = None,
) -> None:
    cfg = settings or TemporalSettings.from_env()
    owns_store = tool_ctx is None
    if tool_ctx is None:
        surreal_url = os.getenv("TLP_SURREAL_URL", "").strip()
        store: Store | SurrealStore = (
            SurrealStore(surreal_url)
            if surreal_url
            else Store(os.getenv("TLP_DB_PATH", "./tlp_dev.sqlite3"))
        )
        active_ctx = TLPToolContext(store=store)
    else:
        active_ctx = tool_ctx

    try:
        client = await connect_temporal_client(cfg)
        worker = build_worker(client, task_queue=cfg.task_queue, tool_ctx=active_ctx)
        logger.info(
            "Starting tlp-workflows worker (address=%s namespace=%s queue=%s cloud=%s)",
            cfg.address,
            cfg.namespace,
            cfg.task_queue,
            cfg.is_cloud,
        )
        await worker.run()
    finally:
        if owns_store:
            active_ctx.store.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()


__all__ = ["build_worker", "main", "run_worker"]
