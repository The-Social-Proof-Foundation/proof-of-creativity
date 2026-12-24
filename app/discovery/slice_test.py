"""24-second slice test: does a short clip cut from a seeded asset match it back?

DripDrop posts are at most 24 seconds, so a seeded song or video only counts as registered when
random 24 s slices of it are recognised. The slices are fingerprinted and searched without being
added to the corpus, and they are deleted with the asset's temp file.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
from dataclasses import dataclass

import structlog

from app.core.database import search_shared_landmarks
from app.core.utils import cleanup_temp_file
from app.services.fingerprint import copied_share, fingerprint_audio, match_landmarks

logger = structlog.get_logger()

SLICE_SECONDS = 24.0
SLICE_COUNT = 3
SLICE_EXCLUDE_ID = "__seed_slice_test__"
FFMPEG_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class SliceTestResult:
    status: str  # passed | failed | no_audio | error
    score: float | None


def slice_test_enabled() -> bool:
    return os.getenv("SEED_SLICE_TEST_ENABLED", "true").lower() in ("1", "true", "yes")


def slice_starts(duration: float, media_id: str, count: int = SLICE_COUNT) -> list[float]:
    """Random slice offsets, repeatable per asset. Media shorter than a slice is tested whole."""
    if duration <= SLICE_SECONDS:
        return [0.0]
    seed = int.from_bytes(hashlib.sha256(media_id.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    return sorted(round(rng.uniform(0.0, duration - SLICE_SECONDS), 2) for _ in range(count))


def _duration_seconds(path: str) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=True,
        )
        return float(json.loads(out.stdout)["format"]["duration"])
    except (subprocess.SubprocessError, KeyError, ValueError, TypeError) as exc:
        logger.warning("Slice test could not read duration", error=str(exc))
        return None


def _cut_audio(path: str, start: float) -> str:
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(SLICE_SECONDS), "-i", path, "-vn", out],
        capture_output=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
        check=True,
    )
    return out


def run_slice_test(path: str, media_id: str, corpus_scopes: list[str]) -> SliceTestResult:
    """Every slice must match `media_id`; the score is the weakest slice's copied share."""
    duration = _duration_seconds(path)
    if duration is None:
        return SliceTestResult("error", None)
    scores: list[float] = []
    for start in slice_starts(duration, media_id):
        slice_path = None
        try:
            slice_path = _cut_audio(path, start)
            landmarks = fingerprint_audio(slice_path)
            if not len(landmarks):
                return SliceTestResult("no_audio", None)
            shared = search_shared_landmarks(landmarks, exclude_media_id=SLICE_EXCLUDE_ID, corpus_scopes=corpus_scopes)
            own = [m for m in match_landmarks(landmarks, shared) if m.media_id == media_id]
            scores.append(copied_share(landmarks, own) if own else 0.0)
        except subprocess.SubprocessError as exc:
            logger.warning("Slice test cut failed", media_id=media_id, start=start, error=str(exc))
            return SliceTestResult("error", None)
        finally:
            if slice_path:
                cleanup_temp_file(slice_path)
    weakest = min(scores)
    return SliceTestResult("passed" if weakest > 0 else "failed", round(weakest, 4))
