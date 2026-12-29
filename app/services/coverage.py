"""How much of a post each source work covers, so each work's redirect scales with its use.

A work's share is its license rate times its coverage of the post. Clips play one after another,
so a post's length is the sum of its own clips. A clip covers its own length; a sound covers the
seconds it was heard. Without every clip's length (an image, or a clip registered before lengths
were recorded) each clip gets an equal part instead.
"""

from __future__ import annotations

from app.services.poc_utils import MEDIA_TYPE_AUDIO

# Below either floor a match is treated as noise and pays nothing.
MIN_COVERAGE = 0.02
MIN_COVERED_SECONDS = 1.0


def post_clips(states: dict[str, dict], own_clips: set[str]) -> list[dict]:
    """The post's own clips, in play order; an audio-only post is its own audio."""
    own = [s for a, s in states.items() if a in own_clips]
    visual = [s for s in own if int(s["media_type"]) != MEDIA_TYPE_AUDIO]
    return visual or own


def post_length_seconds(clips: list[dict]) -> float | None:
    durations = [s.get("duration_s") for s in clips]
    if not durations or any(not d or float(d) <= 0 for d in durations):
        return None
    return sum(float(d) for d in durations)


def heard_seconds(sections: list) -> float:
    return sum(max(0.0, float(end) - float(start)) for start, end in sections)


def clip_coverage(state: dict, clips: list[dict], post_length: float | None) -> float:
    if post_length:
        return min(1.0, float(state.get("duration_s") or 0) / post_length)
    return 1.0 / len(clips) if clips else 1.0


def sound_coverage(sections: list, post_length: float | None) -> float:
    if not post_length:
        return 1.0
    return min(1.0, heard_seconds(sections) / post_length)


def weighted_share_bps(rate_bps: int, coverage: float, covered_seconds: float | None) -> int:
    if coverage < MIN_COVERAGE:
        return 0
    if covered_seconds is not None and covered_seconds < MIN_COVERED_SECONDS:
        return 0
    return int(round(int(rate_bps) * coverage))
