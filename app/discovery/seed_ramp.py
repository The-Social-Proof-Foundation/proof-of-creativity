"""How many more seed assets may start embedding right now.

The seed import ramps on its own instead of waiting on manual review: it admits `start` assets on
the first day, `per_day` more each day after, never more than `total_target`, and holds (admits
nothing new) while the recent embed failure rate is above `max_failure_rate`. Staff edit these in
`seed_import_settings` through the DripDrop admin panel.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class SeedRampSnapshot:
    admitted: int
    first_admitted_at: datetime | None
    recent_jobs: int
    recent_failed: int


@dataclass(frozen=True)
class SeedRampSettings:
    start: int
    per_day: int
    total_target: int
    max_failure_rate: float
    paused: bool = False
    # A handful of failures right after start-up says little about the sources.
    min_jobs_for_rate: int = 50

    @classmethod
    def from_row(cls, row: dict) -> "SeedRampSettings":
        return cls(
            start=int(row["ramp_start"]),
            per_day=int(row["ramp_per_day"]),
            total_target=int(row["total_target"]),
            max_failure_rate=float(row["max_failure_rate"]),
            paused=bool(row["paused"]),
        )


def ramp_cap(settings: SeedRampSettings, first_admitted_at: datetime | None, now: datetime) -> int:
    if first_admitted_at is None:
        return min(settings.start, settings.total_target)
    days = max(0, (now - first_admitted_at).days)
    return min(settings.start + days * settings.per_day, settings.total_target)


def is_holding(settings: SeedRampSettings, snapshot: SeedRampSnapshot) -> bool:
    if snapshot.recent_jobs < settings.min_jobs_for_rate:
        return False
    return snapshot.recent_failed / snapshot.recent_jobs > settings.max_failure_rate


def seed_allowance(settings: SeedRampSettings, snapshot: SeedRampSnapshot, now: datetime) -> int:
    if settings.paused or is_holding(settings, snapshot):
        return 0
    return max(0, ramp_cap(settings, snapshot.first_admitted_at, now) - snapshot.admitted)
