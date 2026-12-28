"""Discovery worker — processes embed jobs internally (no HTTP round-trip)."""

from __future__ import annotations

import asyncio

import structlog
from fastapi import HTTPException

from app.discovery.embedding_service import SeedVideoTooLong, embed_discovered_asset
from app.discovery.lifecycle import LifecycleEvent
from app.discovery.store import DiscoveryStore
from app.discovery.scheduler import DiscoveryScheduler, poll_interval_seconds

logger = structlog.get_logger()

VAULT_PROVISION_EVERY_SECONDS = 600
VAULTS_PER_RUN = 20


class DiscoveryWorker:
    def __init__(self) -> None:
        self.repo = DiscoveryStore()
        self.scheduler = DiscoveryScheduler()
        self._last_vault_run = 0.0

    async def provision_vaults(self) -> None:
        """Create beneficiary vaults for approved seed creators, so their works pay them from the
        first repost. Each run is capped; the rest wait for the next one."""
        import time

        from app.discovery.seed_ramp import SeedRampSettings
        from app.network_config import active_networks
        from app.services.seed_vaults import provision_seed_vaults

        if time.monotonic() - self._last_vault_run < VAULT_PROVISION_EVERY_SECONDS:
            return
        self._last_vault_run = time.monotonic()
        if SeedRampSettings.from_row(self.repo.seed_import_settings()).paused:
            return
        for network in active_networks():
            try:
                result = await provision_seed_vaults(network, VAULTS_PER_RUN)
                if result["provisioned"] or result["failed"]:
                    logger.info(
                        "Seed vaults provisioned",
                        network=network,
                        provisioned=len(result["provisioned"]),
                        failed=len(result["failed"]),
                    )
            except Exception as exc:
                logger.warning("Seed vault provisioning failed", network=network, error=str(exc))

    async def run_forever(self) -> None:
        logger.info("Discovery worker started", poll_interval=poll_interval_seconds())
        # One worker runs per deployment, so anything still 'processing' was cut off by a restart.
        released = self.repo.release_interrupted_jobs()
        if released:
            logger.warning("Requeued embed jobs interrupted by a restart", count=released)
        # Listing sources is slow (paced to stay under their rate limits), so it runs on its own
        # and fingerprinting never waits for it.
        poller = asyncio.create_task(self._poll_forever())
        advancer = asyncio.create_task(self._advance_forever())
        try:
            while True:
                job = self.repo.claim_next_embed_job()
                if not job:
                    await asyncio.sleep(1.0)
                    continue
                await self._process_job(job)
        finally:
            poller.cancel()
            advancer.cancel()

    async def _advance_forever(self) -> None:
        """Admission and on-chain registration, every 15 s, never behind a slow source listing."""
        while True:
            try:
                stats = await asyncio.to_thread(self.scheduler.advance)
                if stats["seed_admitted"] or stats["anchors_queued"]:
                    logger.info("Discovery advanced", **stats)
            except Exception as exc:
                logger.exception("Discovery advance failed", error=str(exc))
            await asyncio.sleep(15)

    async def _poll_forever(self) -> None:
        while True:
            try:
                stats = await asyncio.to_thread(self.scheduler.poll_once)
                if stats["sources"]:
                    logger.info("Discovery scheduler poll complete", **stats)
            except Exception as exc:
                logger.exception("Discovery scheduler poll failed", error=str(exc))
            await self.provision_vaults()
            await asyncio.sleep(max(1, poll_interval_seconds()))

    async def _process_job(self, job: dict) -> None:
        job_id = str(job["id"])
        asset_id = str(job["discovery_asset_id"])
        try:
            asset = self.repo.asset_for_embed(asset_id)
            if not asset:
                raise ValueError(f"discovery asset not found: {asset_id}")

            # An asset un-approved after it was queued must not be fetched.
            if self.repo.asset_review_status(asset_id) != "approved":
                self.repo.complete_job(job_id, status="cancelled", error="asset not approved")
                return

            state = self.repo.asset_lifecycle_state(asset_id)
            if state and state.is_at_least_indexed():
                self.repo.complete_job(job_id, status="completed")
                return

            self.repo.transition_asset(asset_id, LifecycleEvent.START_ACQUIRE)
            result = await embed_discovered_asset(
                discovery_asset_id=asset_id,
                external_source_url=asset["external_source_url"],
                media_type=asset["media_type"],
                creator_x_handle=asset.get("creator_x_handle"),
                creator_tiktok_handle=asset.get("creator_tiktok_handle"),
                creator_confidence=float(asset.get("creator_confidence") or 0),
                creator_candidate_id=asset.get("creator_candidate_id"),
                slice_test=bool(asset.get("seed")),
            )
            self.repo.transition_asset(asset_id, LifecycleEvent.EMBED_COMPLETE)
            self.repo.transition_asset(asset_id, LifecycleEvent.INDEX_COMPLETE)
            self.repo.update_embed_result(
                asset_id,
                work_confidence=result.work_confidence,
                embedding_version=result.embedding_version,
                identity_hash=result.identity_hash,
                corpus_media_id=result.media_id,
            )
            if result.duplicate_of:
                self.repo.mark_duplicate(asset_id, result.duplicate_of, result.duplicate_score or 0.0)
            if result.slice_test is not None:
                self.repo.set_slice_test(asset_id, result.slice_test.status, result.slice_test.score)
            self.repo.complete_job(job_id, status="completed")
            logger.info(
                "Discovery embed job completed",
                job_id=job_id,
                asset_id=asset_id,
                media_id=result.media_id,
                work_confidence=result.work_confidence,
            )
        except SeedVideoTooLong as exc:
            logger.info("Seed video too long; excluded", job_id=job_id, asset_id=asset_id, reason=str(exc))
            self.repo.transition_asset(asset_id, LifecycleEvent.EXCLUDE)
            self.repo.complete_job(job_id, status="cancelled", error=str(exc))
        except HTTPException as exc:
            logger.warning(
                "Discovery embed job failed (client error)",
                job_id=job_id,
                asset_id=asset_id,
                status=exc.status_code,
                detail=exc.detail,
            )
            self.repo.transition_asset(asset_id, LifecycleEvent.FAIL)
            attempts = int(job.get("attempts") or 1)
            max_attempts = int(job.get("max_attempts") or 5)
            if attempts >= max_attempts:
                self.repo.complete_job(job_id, status="failed", error=str(exc.detail))
            else:
                self.repo.defer_job(job_id, delay_seconds=30, error=str(exc.detail))
        except Exception as exc:
            logger.exception("Discovery embed job failed", job_id=job_id, asset_id=asset_id, error=str(exc))
            try:
                self.repo.transition_asset(asset_id, LifecycleEvent.FAIL)
            except Exception:
                pass
            attempts = int(job.get("attempts") or 1)
            max_attempts = int(job.get("max_attempts") or 5)
            if attempts >= max_attempts:
                self.repo.complete_job(job_id, status="failed", error=str(exc))
            else:
                self.repo.defer_job(job_id, delay_seconds=30, error=str(exc))


async def run_discovery_worker() -> None:
    await DiscoveryWorker().run_forever()
