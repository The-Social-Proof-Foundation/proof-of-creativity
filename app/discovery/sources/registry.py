"""Source adapters for off-network creative media discovery."""

from __future__ import annotations

import os

from app.discovery.sources.config_loader import SourceConfig, SourceEntry
from app.discovery.sources.open_media import ADAPTERS as OPEN_MEDIA_ADAPTERS, discover_open_media
from app.discovery.tiktok import PLATFORM_TIKTOK, canonical_tiktok_handle, parse_tiktok_url


def manual_curated_enabled() -> bool:
    return os.getenv("POC_USE_MANUAL_CURATED", os.getenv("DISCOVERY_USE_MANUAL_CURATED", "")).lower() in (
        "1",
        "true",
        "yes",
    )


def discover_manual_curated(config: SourceConfig) -> list[dict]:
    if config.adapter_type != "manual_curated" or not config.enabled:
        return []
    if not manual_curated_enabled():
        return []
    records: list[dict] = []
    for entry in config.entries:
        media_type = _normalize_media_type(entry.media_type)
        records.append(
            {
                "external_source_url": entry.url,
                "media_type": media_type,
                "content_kind": "media",
                "title": entry.title,
                "creator_x_handle": entry.creator_x_handle,
                "trust_score": entry.trust_score if entry.trust_score is not None else config.trust_score,
                "metadata": _with_tiktok_handle(
                    {
                        "title": entry.title,
                        "source": "manual_curated",
                    },
                    entry.creator_tiktok_handle,
                ),
            }
        )
    return records


def _with_tiktok_handle(metadata: dict, handle: str | None) -> dict:
    canonical = canonical_tiktok_handle(handle)
    if canonical:
        metadata["creator_tiktok_handle"] = canonical
    return metadata


def tiktok_discovery_enabled() -> bool:
    return os.getenv("DISCOVERY_TIKTOK_ENABLED", "true").lower() in ("1", "true", "yes")


def discover_tiktok(config: SourceConfig) -> list[dict]:
    """Entries are TikTok video page URLs. The page URL is the stable asset key; the embed step
    resolves the cover image via oEmbed. The creator handle comes from the entry or the URL."""
    if config.adapter_type != "tiktok" or not config.enabled or not tiktok_discovery_enabled():
        return []
    records: list[dict] = []
    for entry in config.entries:
        ref = parse_tiktok_url(entry.url)
        if ref is None:
            continue
        handle = canonical_tiktok_handle(entry.creator_tiktok_handle) or ref.handle
        metadata = _with_tiktok_handle(
            {
                "title": entry.title,
                "source": "tiktok",
                "platform": PLATFORM_TIKTOK,
                "tiktok_url": ref.url,
                "tiktok_video_id": ref.video_id,
            },
            handle,
        )
        records.append(
            {
                "external_source_url": ref.url,
                # Matched on the cover frame (see app.discovery.tiktok).
                "media_type": "image",
                "content_kind": "media",
                "title": entry.title,
                "creator_x_handle": entry.creator_x_handle,
                "trust_score": entry.trust_score if entry.trust_score is not None else config.trust_score,
                "metadata": metadata,
            }
        )
    return records


def _normalize_media_type(media_type: str) -> str:
    normalized = media_type.strip().lower()
    if normalized.startswith("image/"):
        return "image"
    if normalized.startswith("video/"):
        return "video"
    if normalized.startswith("audio/"):
        return "audio"
    if normalized in ("1",):
        return "image"
    if normalized in ("2",):
        return "video"
    if normalized in ("3",):
        return "audio"
    return normalized


def discover_source(config: SourceConfig) -> list[dict]:
    if config.domain != "creative" or config.content_kind != "media":
        return []
    if config.adapter_type == "manual_curated":
        return discover_manual_curated(config)
    if config.adapter_type == "tiktok":
        return discover_tiktok(config)
    if config.adapter_type in OPEN_MEDIA_ADAPTERS:
        return discover_open_media(config)
    return []
