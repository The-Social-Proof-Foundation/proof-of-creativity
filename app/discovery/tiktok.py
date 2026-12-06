"""TikTok as a discovery source.

TikTok video pages are not media files, so discovery stores the page URL (stable, the dedupe
key) and the embed step resolves the current cover image through TikTok's public oEmbed
endpoint (signed CDN URLs expire, so they are never stored). The video itself is not
downloaded: TikTok assets are matched on their cover frame.

Payouts: the chain only provisions off-network identity beneficiaries for X, and TikTok gets no
Move changes. A TikTok creator is paid when their TikTok account is verified with
myso-identity-verification — the match then targets that wallet directly (rights kind 0).
Unverified TikTok creators go to manual review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import structlog

logger = structlog.get_logger()

OEMBED_URL = "https://www.tiktok.com/oembed"
PLATFORM_TIKTOK = "tiktok"

_VIDEO_PATH_RE = re.compile(r"^/@(?P<handle>[A-Za-z0-9_.]+)/(?:video|photo)/(?P<id>\d+)/?$")
_TIKTOK_HOSTS = ("tiktok.com", "www.tiktok.com", "m.tiktok.com", "vm.tiktok.com", "vt.tiktok.com")


@dataclass(frozen=True)
class TikTokVideoRef:
    url: str
    handle: str | None
    video_id: str | None


@dataclass(frozen=True)
class TikTokOEmbed:
    author_handle: str | None
    thumbnail_url: str | None
    title: str | None


def canonical_tiktok_handle(raw: str | None) -> str | None:
    text = (raw or "").strip().lstrip("@").lower()
    return text or None


def is_tiktok_url(url: str | None) -> bool:
    try:
        host = (urlparse(url or "").hostname or "").lower()
    except ValueError:
        return False
    return host in _TIKTOK_HOSTS


def parse_tiktok_url(url: str) -> TikTokVideoRef | None:
    """`https://www.tiktok.com/@handle/video/123` → handle + id. Short links keep only the URL."""
    if not is_tiktok_url(url):
        return None
    parsed = urlparse(url.strip())
    match = _VIDEO_PATH_RE.match(parsed.path or "")
    if not match:
        return TikTokVideoRef(url=url.strip(), handle=None, video_id=None)
    canonical = f"https://www.tiktok.com/@{match.group('handle')}/video/{match.group('id')}"
    return TikTokVideoRef(
        url=canonical,
        handle=canonical_tiktok_handle(match.group("handle")),
        video_id=match.group("id"),
    )


def parse_oembed(body: dict) -> TikTokOEmbed:
    return TikTokOEmbed(
        author_handle=canonical_tiktok_handle(body.get("author_unique_id")),
        thumbnail_url=str(body["thumbnail_url"]) if body.get("thumbnail_url") else None,
        title=str(body["title"]) if body.get("title") else None,
    )


async def fetch_oembed(url: str, *, timeout: float = 15.0) -> TikTokOEmbed:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(OEMBED_URL, params={"url": url})
        resp.raise_for_status()
        return parse_oembed(resp.json())


async def resolve_embed_media_url(page_url: str) -> str:
    """Fresh cover-image URL for a TikTok page, for embedding."""
    oembed = await fetch_oembed(page_url)
    if not oembed.thumbnail_url:
        raise ValueError(f"TikTok oEmbed returned no thumbnail for {page_url}")
    return oembed.thumbnail_url


async def verified_wallet_for_tiktok_handle(handle: str | None) -> str | None:
    """Wallet holding the Verified TikTok badge for `handle`, via myso-identity-verification."""
    canonical = canonical_tiktok_handle(handle)
    if not canonical:
        return None
    from app.services.identity_verification_client import IdentityVerificationClient

    client = IdentityVerificationClient()
    if not client.enabled:
        return None
    try:
        return await client.wallet_for_tiktok_username(canonical)
    except Exception as exc:  # The match falls back to manual review.
        logger.warning("TikTok wallet lookup failed", tiktok_handle=canonical, error=str(exc))
        return None
