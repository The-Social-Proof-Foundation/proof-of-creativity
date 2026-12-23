"""Decide which registered works a video's sounds belong to, and what each is owed."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterable

from app.services.decision_engine import addresses_equal
from app.services.fingerprint import SoundMatch
from app.services.media_asset_submission import (
    COMPENSATION_REVENUE_SHARE,
    USAGE_MUSIC_SOUNDTRACK,
    grant_covers_usage,
)
from app.services.poc_utils import MEDIA_TYPE_AUDIO, MEDIA_TYPE_VIDEO, similarity_float_to_u64_percent

# Two registrations of one recording match about equally well; the earlier one is the original.
SAME_RECORDING_VOTES = 0.8
# A sound explains another when it covers at least this much of the same stretch.
EXPLAINED_OVERLAP = 0.5


def credit_sounds(
    sounds: Iterable[SoundMatch],
    *,
    find_asset: Callable[[str], dict | None],
    threshold: int,
    submitter: str,
    excluded_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """One entry per registered work heard in a video: `{asset_id, sections: [[start, end], ...]}`.

    Decided by matching our own fingerprints only; what the poster declared has no say. For each
    stretch a registered song wins over a video, and the earliest registration over later ones. Sound from the poster's own earlier video, or from the video
    this one already derives from (`excluded_ids`), needs no entry, and its later copies earn none.
    """
    excluded = {str(a) for a in excluded_ids}
    candidates: list[tuple[int, str, SoundMatch, dict]] = []
    for sound in sounds:
        if similarity_float_to_u64_percent(sound.similarity) < threshold:
            continue
        row = find_asset(sound.media_id)
        if not row:
            continue
        media_type = int(row.get("media_type") or 0)
        if media_type == MEDIA_TYPE_AUDIO:
            rank = 0
        elif media_type == MEDIA_TYPE_VIDEO:
            rank = 1
        else:
            continue
        candidates.append((rank, str(row.get("registered_at") or ""), sound, row))

    credited: dict[str, list[list[float]]] = {}
    remaining = candidates
    while remaining:
        rank, _registered, strongest, _row = min(remaining, key=lambda c: (c[0], -c[2].votes))
        equals = [
            c
            for c in remaining
            if c[0] == rank
            and c[2].votes >= SAME_RECORDING_VOTES * strongest.votes
            and c[2].overlap(strongest) >= EXPLAINED_OVERLAP * strongest.seconds
        ]
        _rank, _registered, sound, row = min(equals, key=lambda c: (c[1], -c[2].votes))
        own_video = rank == 1 and any(addresses_equal(c, submitter) for c in row.get("creators") or [])
        if not own_video and str(row["asset_id"]) not in excluded:
            credited.setdefault(str(row["asset_id"]), []).append([sound.start, sound.end])
        remaining = [
            c for c in remaining if c[2].overlap(sound) < EXPLAINED_OVERLAP * c[2].seconds
        ]
    return [
        {"asset_id": asset_id, "sections": sorted(sections)} for asset_id, sections in credited.items()
    ]


def registered_songs(
    sounds: Iterable[SoundMatch], *, find_asset: Callable[[str], dict | None]
) -> list[str]:
    """Every registered song that matched at all, credited or not."""
    rows = (find_asset(media_id) for media_id in {s.media_id for s in sounds})
    return sorted(str(r["asset_id"]) for r in rows if r and int(r.get("media_type") or 0) == MEDIA_TYPE_AUDIO)


def live_usage_grants(chain_fields: dict, row: dict) -> list[dict]:
    """The asset's current grants: on-chain ones when readable, else those stored at registration."""
    if isinstance(chain_fields.get("usage_grants"), list):
        return [
            g.get("fields", g) for g in chain_fields["usage_grants"] if isinstance(g, dict)
        ]
    return list((row.get("rights_json") or {}).get("usage_grants") or [])


def soundtrack_license_bps(grants: Iterable[dict]) -> int:
    """Revenue share a song's owner set for soundtrack use; 0 when they set none or don't allow it."""
    now_ms = int(time.time() * 1000)
    for grant in grants:
        if not grant_covers_usage(grant, USAGE_MUSIC_SOUNDTRACK, now_ms=now_ms):
            continue
        if int(grant.get("compensation_type") or 0) != COMPENSATION_REVENUE_SHARE:
            return 0
        return max(0, min(10_000, int(grant.get("compensation_bps") or 0)))
    return 0
