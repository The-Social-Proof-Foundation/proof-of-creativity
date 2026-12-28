"""Discovery scheduler — polls creative media sources and enqueues embed jobs."""

from __future__ import annotations

import os
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import structlog

from app.discovery.seed_ramp import SeedRampSettings, seed_allowance
from app.discovery.store import DiscoveryStore
from app.discovery.sources.config_loader import SourceConfig, default_sources_config_path, load_sources_config
from app.discovery.sources.open_media import (
    ADAPTERS as OPEN_MEDIA_ADAPTERS,
    SeedSourceUnavailable,
    source_settings,
)
from app.discovery.sources.registry import discover_source

logger = structlog.get_logger()

SEED_POLL_EVERY_HOURS = 24.0
SEED_EMBED_PRIORITY = 500
# A source that failed (rate limit, outage) is tried again after this, not a full cycle later.
SOURCE_RETRY_AFTER = timedelta(hours=1)
# Anchor registrations queued per poll and network: each one is an oracle transaction.
ANCHORS_PER_POLL = 25

CORPUS_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def discovery_enabled() -> bool:
    return os.getenv("DISCOVERY_ENABLED", "true").lower() in ("1", "true", "yes")


def embed_enabled() -> bool:
    return os.getenv("DISCOVERY_EMBED_ENABLED", "true").lower() in ("1", "true", "yes")


def poll_interval_seconds() -> int:
    return int(os.getenv("DISCOVERY_POLL_INTERVAL_SECONDS", "30"))


def seed_min_trust_score() -> float:
    return float(os.getenv("SEED_MIN_TRUST_SCORE", "0.5"))


def _source_uuid(source_id: str) -> str:
    return str(uuid.uuid5(CORPUS_NAMESPACE, source_id))


class DiscoveryScheduler:
    def __init__(self) -> None:
        self.repo = DiscoveryStore()
        self._failed_at: dict[str, datetime] = {}

    def poll_once(self, config_path=None) -> dict[str, int]:
        stats = {"sources": 0, "records": 0, "assets_new": 0, "jobs_enqueued": 0, "seed_admitted": 0}
        if not discovery_enabled():
            return stats
        sources = load_sources_config(config_path or default_sources_config_path())
        import_settings = SeedRampSettings.from_row(self.repo.seed_import_settings())
        for source in sources:
            if not source.enabled:
                continue
            stats["sources"] += 1
            seed = source.adapter_type in OPEN_MEDIA_ADAPTERS
            source_pk = self.repo.upsert_source(
                source_id=_source_uuid(source.id),
                adapter_type=source.adapter_type,
                domain=source.domain,
                trust_score=source.trust_score,
                enabled=source.enabled,
                config=source.raw,
                preserve_controls=seed,
            )
            if seed:
                state = self.repo.source_state(source_pk) or {}
                trust = float(state.get("trust_score", source.trust_score))
                if (
                    import_settings.paused
                    or not state.get("enabled", True)
                    or trust < seed_min_trust_score()
                    or not self._due(source, state.get("last_polled_at"))
                ):
                    continue
                failed_at = self._failed_at.get(source.id)
                if failed_at and datetime.now(timezone.utc) - failed_at < SOURCE_RETRY_AFTER:
                    continue
                source = replace(source, trust_score=trust)
            try:
                records = discover_source(source)
            except SeedSourceUnavailable:
                self._failed_at[source.id] = datetime.now(timezone.utc)
                stats["sources_failed"] = stats.get("sources_failed", 0) + 1
                continue
            self._failed_at.pop(source.id, None)
            self.repo.touch_source_polled(source_pk)
            if seed:
                records = records[: self._room_left(source, source_pk, state.get("max_assets_override"))]
            stats["records"] += len(records)
            for record in records:
                asset_id, created = self._ingest_record(source, source_pk, record)
                if created:
                    stats["assets_new"] += 1
                # Seed rows are embedded from the backlog below, at the ramp's pace.
                if (
                    not seed
                    and embed_enabled()
                    and self._should_embed(source, record)
                    and self.repo.asset_review_status(asset_id) == "approved"
                ):
                    job_id = self.repo.enqueue_embed_job(asset_id, priority_score=int(source.trust_score * 1000))
                    if job_id:
                        stats["jobs_enqueued"] += 1
        # Admission and registration run separately (`advance`), so two never race on one asset.
        return stats

    def advance(self) -> dict[str, int]:
        """The quick part of a poll, run on its own every few seconds: admit seed works to
        fingerprinting at the ramp's pace and queue on-chain registration for finished ones."""
        stats = {"seed_admitted": 0, "anchors_queued": 0}
        if not discovery_enabled():
            return stats
        import_settings = SeedRampSettings.from_row(self.repo.seed_import_settings())
        if embed_enabled():
            stats["seed_admitted"] = self._admit_seed_backlog(import_settings)
            self.repo.prioritize_seed_jobs()
        if not import_settings.paused:
            stats["anchors_queued"] = self._queue_anchors()
        return stats

    def _queue_anchors(self) -> int:
        """Register reusable seed works on chain so any platform can repost them by id."""
        from app.db.oracle_repository import JobRepository
        from app.network_config import active_networks

        jobs = JobRepository()
        queued = 0
        for network in active_networks():
            for asset_id in self.repo.assets_needing_anchor(network, ANCHORS_PER_POLL):
                key = f"seed:{asset_id}"
                if jobs.has_active_job_for_post(network, "anchor_seed_asset", key):
                    continue
                jobs.enqueue(network, key, job_type="anchor_seed_asset", payload={"discovery_asset_id": asset_id})
                queued += 1
        return queued

    def dry_run(self, config_path=None) -> dict[str, dict]:
        """List and rank every enabled seed source without writing anything or downloading media."""
        report: dict[str, dict] = {}
        for source in load_sources_config(config_path or default_sources_config_path()):
            if not source.enabled or source.adapter_type not in OPEN_MEDIA_ADAPTERS:
                continue
            records = discover_source(source)
            limit = self._max_assets(source)
            if limit is not None:
                records = records[:limit]
            by_media: dict[str, int] = {}
            by_rights: dict[str, int] = {}
            for record in records:
                by_media[record["media_type"]] = by_media.get(record["media_type"], 0) + 1
                rights = record.get("rights_class") or "unknown"
                by_rights[rights] = by_rights.get(rights, 0) + 1
            report[source.id] = {"kept": len(records), "media_types": by_media, "rights_classes": by_rights}
        return report

    def _admit_seed_backlog(self, settings: SeedRampSettings) -> int:
        allowance = seed_allowance(
            settings,
            self.repo.seed_ramp_snapshot(),
            datetime.now(timezone.utc),
        )
        admitted = 0
        # One priority for every seed job: the worker then takes them in admission order.
        for asset in self.repo.seed_backlog(allowance):
            if self.repo.enqueue_embed_job(asset["id"], priority_score=SEED_EMBED_PRIORITY):
                admitted += 1
        return admitted

    @staticmethod
    def _max_assets(source: SourceConfig) -> int | None:
        raw = source_settings(source).get("max_assets")
        return int(raw) if raw is not None else None

    def _room_left(self, source: SourceConfig, source_pk: str, override: int | None = None) -> int | None:
        """How many rows this source may still add before reaching its cap (None: no cap). A staff
        override from the admin panel wins over the YAML `max_assets`."""
        limit = override if override is not None else self._max_assets(source)
        if limit is None:
            return None
        return max(0, limit - self.repo.source_asset_count(source_pk))

    def _ingest_record(self, source: SourceConfig, source_pk: str, record: dict) -> tuple[str, bool]:
        return self.repo.upsert_asset(
            source_id=source_pk,
            external_source_url=record["external_source_url"],
            media_type=record["media_type"],
            content_kind=record.get("content_kind") or "media",
            trust_score=float(record.get("trust_score") or source.trust_score),
            creator_x_handle=record.get("creator_x_handle"),
            creator_confidence=float(record.get("creator_confidence") or 0),
            metadata=record.get("metadata") or {},
            priority_score=int(float(record.get("trust_score") or source.trust_score) * 1000),
            review_status=record.get("review_status") or "approved",
            popularity_score=record.get("popularity_score"),
            license=record.get("license"),
            rights_class=record.get("rights_class"),
            approve_creator=bool(record.get("approve_creator")),
        )

    @staticmethod
    def _due(source: SourceConfig, last: datetime | None) -> bool:
        """Seed sources call public APIs, so they run on their own slow cycle, not every poll."""
        hours = float(source_settings(source).get("poll_every_hours") or SEED_POLL_EVERY_HOURS)
        return last is None or datetime.now(timezone.utc) - last >= timedelta(hours=hours)

    @staticmethod
    def _should_embed(source: SourceConfig, record: dict) -> bool:
        return (
            source.domain == "creative"
            and (record.get("content_kind") or source.content_kind) == "media"
        )
