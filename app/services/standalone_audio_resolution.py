"""Private-source validation for standalone catalog audio resolution."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.core.utils import cleanup_temp_file, new_media_id
from app.services.analysis.media_fetcher import download_media
from app.services.media_similarity import detect_audio_similarity
from app.services.poc_utils import similarity_float_to_u64_percent

AUDIO_FINGERPRINT_PREFIX = b"dripdrop:observed_fp:v2:audio:"


@dataclass(frozen=True)
class StandaloneAudioAnalysis:
    path: str
    media_id: str
    highest_similarity_bps: int
    matched_media_ids: tuple[str, ...]
    # (corpus media_id, similarity percent 0–100) per match, for registration dedup.
    match_scores: tuple[tuple[str, int], ...] = ()


def _hex_bytes(value: str) -> bytes:
    return bytes.fromhex(str(value or "").lower().removeprefix("0x"))


def verify_audio_commitments(
    path: str,
    *,
    content_commitment_hex: str,
    observed_fingerprint_commitment_hex: str,
) -> None:
    content = Path(path).read_bytes()
    if not content:
        raise ValueError("standalone audio source is empty")
    digest = hashlib.sha256(content).digest()
    if digest != _hex_bytes(content_commitment_hex):
        raise ValueError("standalone audio content commitment mismatch")
    fingerprint = hashlib.sha256(AUDIO_FINGERPRINT_PREFIX + digest).digest()
    if fingerprint != _hex_bytes(observed_fingerprint_commitment_hex):
        raise ValueError("standalone audio fingerprint commitment mismatch")


async def fetch_and_analyze_standalone_audio(
    *,
    source_url: str,
    content_commitment_hex: str,
    observed_fingerprint_commitment_hex: str,
) -> StandaloneAudioAnalysis:
    path, _content_type = await download_media(source_url)
    try:
        verify_audio_commitments(
            path,
            content_commitment_hex=content_commitment_hex,
            observed_fingerprint_commitment_hex=observed_fingerprint_commitment_hex,
        )
        media_id = new_media_id()
        matches = await detect_audio_similarity(path, media_id)
        highest = max(
            (similarity_float_to_u64_percent(match.similarity_score) * 100 for match in matches),
            default=0,
        )
        return StandaloneAudioAnalysis(
            path=path,
            media_id=media_id,
            highest_similarity_bps=highest,
            matched_media_ids=tuple(match.media_id for match in matches),
            match_scores=tuple(
                (match.media_id, similarity_float_to_u64_percent(match.similarity_score))
                for match in matches
            ),
        )
    finally:
        cleanup_temp_file(path)
