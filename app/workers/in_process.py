"""Run the chain sync, oracle and discovery workers inside the API process.

For single-service deploys (Railway) where only the API is started. Each worker
gets its own thread and event loop: the oracle worker does CPU-heavy media
analysis that would otherwise stall API requests on the server loop.
Run only one API replica with this on, or workers will sync and process twice.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Awaitable, Callable

import structlog

logger = structlog.get_logger()

_RESTART_DELAY_SECS = 15
_started = False


def workers_in_api_enabled() -> bool:
    raw = os.getenv("POC_RUN_WORKERS_IN_API")
    if raw is not None and raw.strip():
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    # Railway deploys only the API service (it ignores railway.toml [variables]), so
    # default on there; set POC_RUN_WORKERS_IN_API=false when running workers as separate services.
    return bool(os.getenv("RAILWAY_SERVICE_ID"))


_SYNC_FETCH_THREADS = 32


async def _run_sync() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from app.network_config import active_networks

    # Catch-up fetches a batch of checkpoints at once via asyncio.to_thread; the default
    # pool is min(32, cpus + 4) threads, which caps that at 6 on a 2-CPU container.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=_SYNC_FETCH_THREADS, thread_name_prefix="poc-sync-fetch")
    )
    networks = active_networks()
    if os.getenv("POC_SYNC_MODE", "grpc").strip().lower() == "indexer":
        from app.chain.indexer_sync import run_indexer_sync_for_network

        await asyncio.gather(*(run_indexer_sync_for_network(n) for n in networks))
        return
    from app.workers.grpc_sync_worker import run_grpc_sync_workers

    await run_grpc_sync_workers(networks)


async def _run_oracle() -> None:
    from app.network_config import active_networks
    from app.workers.oracle_worker import run_oracle_workers

    await run_oracle_workers(active_networks())


async def _run_discovery() -> None:
    from app.workers.discovery_worker import run_discovery_worker

    await run_discovery_worker()


def _supervise(name: str, main: Callable[[], Awaitable[None]]) -> None:
    while True:
        try:
            asyncio.run(main())
            logger.warning("In-process worker exited; restarting", worker=name)
        except Exception as exc:
            logger.error("In-process worker crashed; restarting", worker=name, error=str(exc))
        time.sleep(_RESTART_DELAY_SECS)


def start_workers_in_api() -> bool:
    """Start the sync and oracle workers on daemon threads. Returns whether they started."""
    global _started
    if _started or not workers_in_api_enabled():
        return False
    _started = True
    # The discovery worker fingerprints seed works, queues their on-chain registration and creates
    # creator vaults; without it the seed catalog stays empty.
    for name, main in (
        ("grpc-sync", _run_sync),
        ("oracle-worker", _run_oracle),
        ("discovery-worker", _run_discovery),
    ):
        threading.Thread(target=_supervise, args=(name, main), name=f"poc-{name}", daemon=True).start()
    logger.info("Started sync, oracle and discovery workers inside the API process")
    return True
