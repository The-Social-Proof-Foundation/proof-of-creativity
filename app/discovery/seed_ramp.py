"""How many more seed assets may start embedding right now.

There is no daily limit: the import keeps a fixed number of seed embed jobs waiting so the workers
never run dry, and admits more as they finish. It admits nothing while paused, or while the recent
embed failure rate is above `max_failure_rate` (a broken source or fetcher would otherwise burn
through the backlog). Staff edit both in `seed_import_settings` through the DripDrop admin panel.
"""

from __future__ import annotations

from dataclasses import dataclass

# Seed embed jobs kept waiting. Admitting the whole backlog at once would bury user uploads'
# jobs under thousands of seed rows; this keeps the queue full without flooding it.
EMBED_QUEUE_TARGET = 200


@dataclass(frozen=True)
class SeedRampSnapshot:
    admitted: int
    queued: int
    recent_jobs: int
    recent_failed: int


@dataclass(frozen=True)
class SeedRampSettings:
    max_failure_rate: float
    paused: bool = False
    # A handful of failures right after start-up says little about the sources.
    min_jobs_for_rate: int = 50

    @classmethod
    def from_row(cls, row: dict) -> "SeedRampSettings":
        return cls(max_failure_rate=float(row["max_failure_rate"]), paused=bool(row["paused"]))


def is_holding(settings: SeedRampSettings, snapshot: SeedRampSnapshot) -> bool:
    if snapshot.recent_jobs < settings.min_jobs_for_rate:
        return False
    return snapshot.recent_failed / snapshot.recent_jobs > settings.max_failure_rate


def seed_allowance(settings: SeedRampSettings, snapshot: SeedRampSnapshot) -> int:
    if settings.paused or is_holding(settings, snapshot):
        return 0
    return max(0, EMBED_QUEUE_TARGET - snapshot.queued)
