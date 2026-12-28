"""Embed off-network assets without persisting raw media."""

from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass

import httpx
import structlog
from fastapi import HTTPException

from app.core.utils import cleanup_temp_file
from app.discovery.confidence import cold_start_work_confidence
from app.discovery.context import discovered_context
from app.discovery.identity import resolve_identity_hash
from app.discovery.tiktok import is_tiktok_url, resolve_embed_media_url
from app.services.analysis.media_fetcher import download_media
from app.discovery.slice_test import SliceTestResult, run_slice_test, slice_test_enabled
from app.services.media_similarity import (
    corpus_search_kwargs,
    detect_audio_similarity,
    detect_image_similarity,
    set_active_embedding_context,
)
from app.services.poc_utils import MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, MEDIA_TYPE_VIDEO
from app.services.poc_video import analyze_video_similarity

logger = structlog.get_logger()

_ALLOWED_MEDIA_TYPES = frozenset({"image", "audio", "video", "1", "2", "3"})


@dataclass
class EmbedResult:
    media_id: str
    work_confidence: float
    embedding_version: str
    embedding_model: str
    identity_hash: str | None = None
    slice_test: SliceTestResult | None = None
    duplicate_of: str | None = None
    duplicate_score: float | None = None


class SeedVideoTooLong(Exception):
    """A seed video is longer than reposts need; it is excluded rather than fingerprinted."""


# A 3-minute clip is well under this; bigger files are feature-length masters.
SEED_MAX_VIDEO_BYTES = 200 * 1024 * 1024


async def remote_size_bytes(url: str) -> int | None:
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.head(url)
        length = resp.headers.get("content-length")
        return int(length) if resp.status_code < 400 and length else None
    except (httpx.HTTPError, ValueError):
        return None


def media_duration_seconds(path: str) -> float | None:
    import subprocess

    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
        return float(out) if out else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def duplicate_threshold() -> float:
    return float(os.getenv("SEED_DUPLICATE_THRESHOLD", "0.97"))


def earlier_copy(matches: list, discovery_asset_id: str) -> tuple[str | None, float | None]:
    """The already-registered discovered asset this one is a copy of, if any.

    Openverse also indexes Commons, so the same picture often arrives twice. The copy is linked to
    the earlier record; neither record's creator or rights are changed.
    """
    best: tuple[str | None, float | None] = (None, None)
    for match in matches:
        details = match.match_details or {}
        other = details.get("discovery_asset_id")
        if details.get("corpus_scope") != "discovered" or not other or str(other) == discovery_asset_id:
            continue
        if match.similarity_score >= duplicate_threshold() and match.similarity_score > (best[1] or 0):
            best = (str(other), float(match.similarity_score))
    return best


def _normalize_media_type(media_type: str) -> str:
    return media_type.strip().lower().split(";", 1)[0].strip()


def validate_embed_media_type(media_type: str) -> str:
    normalized = _normalize_media_type(media_type)
    if normalized.startswith("image/"):
        return "image"
    if normalized.startswith("video/"):
        return "video"
    if normalized.startswith("audio/"):
        return "audio"
    if normalized not in _ALLOWED_MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                "media_type must be one of image, audio, video "
                f"(got {media_type!r}); factual text/JSON is not embeddable"
            ),
        )
    if normalized in ("1",):
        return "image"
    if normalized in ("2",):
        return "video"
    if normalized in ("3",):
        return "audio"
    return normalized


def _media_type_code(media_type: str) -> int:
    normalized = validate_embed_media_type(media_type)
    if normalized == "audio":
        return MEDIA_TYPE_AUDIO
    if normalized == "video":
        return MEDIA_TYPE_VIDEO
    return MEDIA_TYPE_IMAGE


def _is_unreadable_media_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    needles = (
        "cannot identify image file",
        "unidentifiedimageerror",
        "unsupported media",
        "invalid data found when processing input",
        "does not look like",
        "not a valid",
        "no such file",
        "failed to open",
    )
    return any(n in msg for n in needles)


async def embed_discovered_asset(
    *,
    discovery_asset_id: str,
    external_source_url: str,
    media_type: str,
    embedding_version: str | None = None,
    creator_x_handle: str | None = None,
    creator_confidence: float = 0.0,
    creator_candidate_id: str | None = None,
    creator_tiktok_handle: str | None = None,
    slice_test: bool = False,
) -> EmbedResult:
    code = _media_type_code(media_type)
    identity_hash = resolve_identity_hash(creator_x_handle)
    ctx = discovered_context(
        discovery_asset_id=discovery_asset_id,
        embedding_version=embedding_version,
        creator_x_handle=creator_x_handle,
        creator_confidence=creator_confidence,
        identity_hash=identity_hash,
        creator_candidate_id=creator_candidate_id,
        creator_tiktok_handle=creator_tiktok_handle,
    )
    media_id = f"disc_{uuid.uuid4()}"
    if slice_test and code == MEDIA_TYPE_VIDEO and not is_tiktok_url(external_source_url):
        from app.discovery.sources.open_media import SEED_MAX_VIDEO_SECONDS

        # ffprobe reads just the header over HTTP: a long film is skipped without downloading it.
        remote = await asyncio.to_thread(media_duration_seconds, external_source_url)
        if remote is not None and remote > SEED_MAX_VIDEO_SECONDS:
            raise SeedVideoTooLong(f"{remote:.0f}s is longer than {SEED_MAX_VIDEO_SECONDS}s")
        size = await remote_size_bytes(external_source_url)
        if size is not None and size > SEED_MAX_VIDEO_BYTES:
            raise SeedVideoTooLong(f"{size} bytes is larger than {SEED_MAX_VIDEO_BYTES}")
    try:
        fetch_url = external_source_url
        if is_tiktok_url(external_source_url):
            fetch_url = await resolve_embed_media_url(external_source_url)
        path, _content_type = await download_media(fetch_url)
    except ValueError as exc:
        # A seed file too big to download is skipped for good, not retried.
        if slice_test and "exceeds max bytes" in str(exc):
            raise SeedVideoTooLong(str(exc)) from exc
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        logger.warning(
            "Discovery embed media download failed",
            discovery_asset_id=discovery_asset_id,
            external_source_url=external_source_url,
            http_status=status,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail=f"failed to download media from {external_source_url}: HTTP {status}",
        ) from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "Discovery embed media download failed",
            discovery_asset_id=discovery_asset_id,
            external_source_url=external_source_url,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail=f"failed to download media from {external_source_url}: {exc}",
        ) from exc
    try:
        if slice_test and code == MEDIA_TYPE_VIDEO:
            from app.discovery.sources.open_media import SEED_MAX_VIDEO_SECONDS

            duration = await asyncio.to_thread(media_duration_seconds, path)
            if duration is not None and duration > SEED_MAX_VIDEO_SECONDS:
                raise SeedVideoTooLong(f"{duration:.0f}s is longer than {SEED_MAX_VIDEO_SECONDS}s")
        set_active_embedding_context(ctx)
        matches = []
        try:
            if code == MEDIA_TYPE_IMAGE:
                matches = await detect_image_similarity(path, media_id)
            elif code == MEDIA_TYPE_AUDIO:
                matches = await detect_audio_similarity(path, media_id)
            elif code == MEDIA_TYPE_VIDEO:
                analysis = await asyncio.to_thread(
                    analyze_video_similarity, path, media_id
                )
                matches = analysis.matches
            else:
                matches = await detect_image_similarity(path, media_id)
        except Exception as exc:
            if _is_unreadable_media_error(exc):
                logger.warning(
                    "Unsupported media for discovery embed",
                    discovery_asset_id=discovery_asset_id,
                    external_source_url=external_source_url,
                    media_type=media_type,
                    error=str(exc),
                )
                raise HTTPException(
                    status_code=422,
                    detail=f"unsupported media: downloaded bytes are not valid {media_type}",
                ) from exc
            logger.error(
                "Discovery embed similarity failed",
                discovery_asset_id=discovery_asset_id,
                external_source_url=external_source_url,
                media_type=media_type,
                error=str(exc),
            )
            raise

        duplicate_of, duplicate_score = earlier_copy(matches, discovery_asset_id)
        work_confidence = max((m.similarity_score for m in matches), default=cold_start_work_confidence())
        ctx.work_confidence = work_confidence
        slice_result = None
        if slice_test and slice_test_enabled() and code in (MEDIA_TYPE_AUDIO, MEDIA_TYPE_VIDEO):
            slice_result = await asyncio.to_thread(
                run_slice_test, path, media_id, corpus_search_kwargs()["corpus_scopes"]
            )
            logger.info(
                "Discovery slice test",
                discovery_asset_id=discovery_asset_id,
                status=slice_result.status,
                score=slice_result.score,
            )
        logger.info(
            "Discovery asset embedded",
            discovery_asset_id=discovery_asset_id,
            media_id=media_id,
            work_confidence=work_confidence,
        )
        return EmbedResult(
            media_id=media_id,
            work_confidence=work_confidence,
            embedding_version=ctx.embedding_version,
            embedding_model=ctx.embedding_model,
            identity_hash=identity_hash,
            slice_test=slice_result,
            duplicate_of=duplicate_of,
            duplicate_score=duplicate_score,
        )
    finally:
        set_active_embedding_context(None)
        cleanup_temp_file(path)


# Backward-compatible alias during migration.
embed_discovered_asset = embed_discovered_asset
