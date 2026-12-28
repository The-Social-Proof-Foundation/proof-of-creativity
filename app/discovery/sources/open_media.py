"""Seed-corpus adapters: popular open-license media and fingerprint-only archives.

Each adapter lists candidates with a popularity number from its own source, the most popular
`top_fraction` are kept, and the kept rows land as `pending` until someone approves them. Media
is only ever downloaded at embed time, to a temp file that is deleted after fingerprinting.

Source `config:` keys shared by every adapter:
  candidates    how many items to list before ranking (default 200)
  top_fraction  share of the ranked list to keep (default 0.15)
  auto_approve  skip review for this source (default false)
  max_assets    stop adding rows from this source once it holds this many (default: no cap)
  queries       list of searches (or `categories` for Commons) used in turn, one per poll cycle,
                so later polls reach works the first search never listed
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable

import httpx
import structlog

from app.discovery.sources.config_loader import SourceConfig

logger = structlog.get_logger()

# Wikimedia asks API clients to identify themselves with a project URL.
USER_AGENT = "MySocial-ProofOfCreativity-Seed/1.0 (https://mysocial.network)"
HTTP_TIMEOUT = 30.0
DEFAULT_CANDIDATES = 200
# Reposts are clips of at most 24 s; longer seed videos only cost fingerprinting time.
SEED_MAX_VIDEO_SECONDS = 180
DEFAULT_TOP_FRACTION = 0.15

OPEN_LICENSES = frozenset({"cc0", "pdm", "by", "by-sa"})

OPENVERSE_URL = "https://api.openverse.org/v1/{media}/"
OPENVERSE_PAGE_SIZE = 20  # Anonymous Openverse requests are capped at 20 per page.
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
COMMONS_BATCH = 50
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_METADATA_URL = "https://archive.org/metadata/{identifier}"
ARCHIVE_DOWNLOAD_URL = "https://archive.org/download/{identifier}/{name}"

_ARCHIVE_FORMATS = {
    "movies": ("h.264", "mpeg4", "512kb mpeg4", "h.264 ia"),
    "audio": ("vbr mp3", "mp3", "128kbps mp3", "ogg vorbis"),
}


# Minimum seconds between requests to one host. Anonymous Openverse allows a burst of about five
# requests a minute; Wikimedia and the Internet Archive ask clients not to hammer them.
HOST_MIN_INTERVAL = {"api.openverse.org": 13.0, "commons.wikimedia.org": 1.0, "archive.org": 1.0}
MAX_RETRIES = 3
MAX_RETRY_WAIT = 120.0


class PoliteClient:
    """httpx client that paces requests per host and retries 429/503, honoring Retry-After."""

    def __init__(self, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self._http = httpx.Client(timeout=HTTP_TIMEOUT, follow_redirects=True, headers={"User-Agent": USER_AGENT})
        self._sleep = sleep
        self._clock = clock
        self._last: dict[str, float] = {}

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc) -> None:
        self._http.close()

    def _pace(self, host: str) -> None:
        gap = HOST_MIN_INTERVAL.get(host, 0.0)
        last = self._last.get(host)
        if last is not None and gap:
            wait = gap - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last[host] = self._clock()

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        host = httpx.URL(url).host
        for attempt in range(MAX_RETRIES + 1):
            self._pace(host)
            resp = self._http.get(url, **kwargs)
            if resp.status_code not in (429, 503) or attempt == MAX_RETRIES:
                return resp
            try:
                wait = float(resp.headers.get("retry-after", ""))
            except ValueError:
                wait = 15.0 * (attempt + 1)
            logger.info("Seed source rate limited; waiting", host=host, wait_seconds=wait)
            self._sleep(min(MAX_RETRY_WAIT, max(1.0, wait)))
        return resp


def _client() -> PoliteClient:
    return PoliteClient()


def source_settings(source: SourceConfig) -> dict[str, Any]:
    cfg = source.raw.get("config") or {}
    return cfg if isinstance(cfg, dict) else {}


def _candidates(cfg: dict) -> int:
    return max(1, int(cfg.get("candidates") or DEFAULT_CANDIDATES))


def rotating_choice(cfg: dict, list_key: str, single_key: str, default: str, now: float | None = None) -> str:
    """The `list_key` entry for the current poll cycle, else `single_key`, else `default`."""
    options = [str(o) for o in (cfg.get(list_key) or []) if str(o).strip()]
    if not options:
        value = cfg.get(single_key)
        return default if value is None else str(value)
    hours = float(cfg.get("poll_every_hours") or 24.0)
    cycle = int((time.time() if now is None else now) // (hours * 3600))
    return options[cycle % len(options)]


def rights_class_for_license(license_code: str | None) -> str:
    """`open` media may be reused; anything else is only fingerprinted for attribution."""
    return "open" if (license_code or "").strip().lower() in OPEN_LICENSES else "fingerprint_only"


def normalize_license(raw: str | None) -> str | None:
    """'CC BY-SA 4.0', 'by-sa', 'http://creativecommons.org/licenses/by/4.0/' → 'by-sa' / 'by'."""
    text = (raw or "").strip().lower()
    if not text:
        return None
    if "publicdomain/zero" in text or text in ("cc0", "cc0 1.0", "cc-zero") or "creative commons 0" in text:
        return "cc0"
    if "publicdomain/mark" in text or text in ("pdm", "public domain", "pd") or text.startswith("public domain"):
        return "pdm"
    if "licenses/" in text:
        text = text.split("licenses/", 1)[1].split("/", 1)[0]
    text = text.replace("cc ", "").replace("cc-", "").replace("attribution", "by").strip()
    code = text.split(" ", 1)[0]
    return code or None


_X_PROFILE = re.compile(r"(?:^|[/\s\"'=])(?:www\.)?(?:twitter|x)\.com/@?([A-Za-z0-9_]{1,15})(?=[/?#\"'\s<]|$)", re.I)
_X_NOT_PROFILES = frozenset({"home", "intent", "share", "i", "search", "hashtag", "explore", "settings", "login"})

# The source itself links the creator to this X profile; a name match alone never counts.
SOURCE_LINKED_CREATOR_CONFIDENCE = 0.9


def x_handle_from(text: str | None) -> str | None:
    """The X handle a creator link or the source's creator HTML points to, if any."""
    for match in _X_PROFILE.finditer(text or ""):
        handle = match.group(1)
        if handle.lower() not in _X_NOT_PROFILES:
            return handle.lower()
    return None


def select_top(records: list[dict], fraction: float) -> list[dict]:
    """The most popular `fraction` of records (at least one), highest first."""
    if not records:
        return []
    fraction = min(1.0, max(0.0, fraction))
    keep = max(1, math.ceil(len(records) * fraction))
    ranked = sorted(records, key=lambda r: float(r.get("popularity_score") or 0), reverse=True)
    return ranked[:keep]


def _record(
    source: SourceConfig,
    *,
    url: str,
    media_type: str,
    title: str | None,
    creator_name: str | None,
    license_code: str | None,
    license_url: str | None,
    popularity: float,
    page_url: str | None,
    extra: dict | None = None,
    creator_link: str | None = None,
) -> dict:
    cfg = source_settings(source)
    handle = x_handle_from(creator_link)
    metadata = {
        "title": title,
        "source": source.adapter_type,
        "creator_name": creator_name,
        "license": license_code,
        "license_url": license_url,
        "source_page_url": page_url,
        **(extra or {}),
    }
    return {
        "external_source_url": url,
        "media_type": media_type,
        "content_kind": "media",
        "title": title,
        "creator_x_handle": handle,
        "creator_confidence": SOURCE_LINKED_CREATOR_CONFIDENCE if handle else 0.0,
        # Approved sources vouch for their own creator links, so the creator is approved with them.
        "approve_creator": bool(handle and cfg.get("auto_approve")),
        "trust_score": source.trust_score,
        "popularity_score": float(popularity),
        "license": license_code,
        "rights_class": rights_class_for_license(license_code),
        "review_status": "approved" if cfg.get("auto_approve") else "pending",
        "metadata": {k: v for k, v in metadata.items() if v is not None},
    }


# --- Openverse -------------------------------------------------------------------------------


def parse_openverse_results(source: SourceConfig, media: str, results: list[dict], offset: int, total: int) -> list[dict]:
    """Openverse has no popularity sort, so its relevance order stands in for popularity."""
    records = []
    for i, item in enumerate(results):
        url = item.get("url")
        if not url:
            continue
        license_code = normalize_license(item.get("license"))
        records.append(
            _record(
                source,
                url=url,
                media_type="audio" if media == "audio" else "image",
                title=item.get("title"),
                creator_name=item.get("creator"),
                license_code=license_code,
                license_url=item.get("license_url"),
                popularity=total - (offset + i),
                page_url=item.get("foreign_landing_url"),
                creator_link=item.get("creator_url"),
                extra={
                    "provider": item.get("provider") or item.get("source"),
                    # Openverse audio: music, sound_effect, podcast, audiobook, news, pronunciation.
                    "audio_category": item.get("category") if media == "audio" else None,
                },
            )
        )
    return records


def fetch_openverse(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    media = "audio" if str(cfg.get("media") or "images").startswith("audio") else "images"
    want = _candidates(cfg)
    licenses = ",".join(cfg.get("licenses") or sorted(OPEN_LICENSES))
    query = rotating_choice(cfg, "queries", "query", "")
    params: dict[str, Any] = {"q": query, "license": licenses, "page_size": OPENVERSE_PAGE_SIZE}
    if cfg.get("category"):
        params["category"] = cfg["category"]
    records: list[dict] = []
    with _client() as client:
        page = 1
        while len(records) < want:
            try:
                resp = client.get(OPENVERSE_URL.format(media=media), params={**params, "page": page})
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                # Openverse caps how deep anonymous paging goes; keep the pages already listed.
                if not records:
                    raise
                logger.info("Openverse paging stopped", source_id=source.id, page=page, error=str(exc))
                break
            results = resp.json().get("results") or []
            if not results:
                break
            records.extend(parse_openverse_results(source, media, results, len(records), want))
            page += 1
    return records[:want]


# --- Wikimedia Commons -----------------------------------------------------------------------


def _commons_meta(extmetadata: dict, key: str) -> str | None:
    value = (extmetadata.get(key) or {}).get("value")
    return str(value).strip() if value else None


def parse_commons_pages(source: SourceConfig, pages: dict) -> list[dict]:
    """Popularity is how many wiki pages, across all languages, use the file. Videos longer than
    `max_video_seconds`, or of unknown length, are dropped."""
    limit = float(source_settings(source).get("max_video_seconds") or SEED_MAX_VIDEO_SECONDS)
    records = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("url")
        mime = str(info.get("mime") or "")
        if not url or not mime.split("/", 1)[0] in ("image", "audio", "video"):
            continue
        if mime.startswith("video/") and not 0 < float(info.get("duration") or 0) <= limit:
            continue
        ext = info.get("extmetadata") or {}
        license_code = normalize_license(_commons_meta(ext, "LicenseShortName") or _commons_meta(ext, "LicenseUrl"))
        records.append(
            _record(
                source,
                url=url,
                media_type=mime.split("/", 1)[0],
                title=(page.get("title") or "").removeprefix("File:") or None,
                creator_name=_commons_meta(ext, "Artist"),
                license_code=license_code,
                license_url=_commons_meta(ext, "LicenseUrl"),
                popularity=len(page.get("globalusage") or []),
                page_url=info.get("descriptionurl"),
                creator_link=_commons_meta(ext, "Artist"),
            )
        )
    return records


def fetch_wikimedia_commons(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    category = rotating_choice(cfg, "categories", "category", "Featured pictures on Wikimedia Commons")
    if not category.startswith("Category:"):
        category = f"Category:{category}"
    want = _candidates(cfg)
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": COMMONS_BATCH,
        "prop": "imageinfo|globalusage",
        # `size` also carries `duration` for audio and video files.
        "iiprop": "url|mime|size|extmetadata",
        "gulimit": "max",
    }
    pages: dict[str, dict] = {}
    with _client() as client:
        while len(pages) < want:
            resp = client.get(COMMONS_API_URL, params=params)
            resp.raise_for_status()
            body = resp.json()
            for pid, page in ((body.get("query") or {}).get("pages") or {}).items():
                merged = pages.setdefault(pid, {})
                usage = (merged.get("globalusage") or []) + (page.get("globalusage") or [])
                merged.update(page)
                merged["globalusage"] = usage
            cont = body.get("continue")
            if not cont:
                break
            params.update(cont)
    return parse_commons_pages(source, pages)[:want]


# --- Internet Archive (public domain collections and Vine uploads) ---------------------------


def parse_runtime_seconds(raw: Any) -> float | None:
    """Archive `runtime`: '00:05:32', '5:32', '332', '332 seconds' or '5 min'; None if unknown."""
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    text = str(raw or "").strip().lower()
    if not text:
        return None
    if ":" in text:
        try:
            seconds = 0.0
            for part in text.split(":"):
                seconds = seconds * 60 + float(part)
            return seconds
        except ValueError:
            return None
    match = re.match(r"([\d.]+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes)?\b", text)
    if not match:
        return None
    value = float(match.group(1))
    return value * 60 if (match.group(2) or "").startswith("m") else value


def parse_archive_docs(source: SourceConfig, docs: list[dict]) -> list[dict]:
    """Popularity is download count. The playable file is found later, only for kept items.
    Videos listed as longer than `max_video_seconds` are dropped."""
    limit = float(source_settings(source).get("max_video_seconds") or SEED_MAX_VIDEO_SECONDS)
    records = []
    for doc in docs:
        identifier = doc.get("identifier")
        if not identifier:
            continue
        runtime = parse_runtime_seconds(doc.get("runtime"))
        if str(doc.get("mediatype") or "movies") != "audio" and runtime is not None and runtime > limit:
            continue
        mediatype = str(doc.get("mediatype") or "movies")
        creator = doc.get("creator")
        if isinstance(creator, list):
            creator = creator[0] if creator else None
        license_url = doc.get("licenseurl")
        records.append(
            _record(
                source,
                url=f"https://archive.org/details/{identifier}",
                media_type="audio" if mediatype == "audio" else "video",
                title=doc.get("title") if isinstance(doc.get("title"), str) else None,
                creator_name=creator,
                license_code=normalize_license(license_url),
                license_url=license_url,
                popularity=float(doc.get("downloads") or 0),
                page_url=f"https://archive.org/details/{identifier}",
                extra={"archive_identifier": identifier, "archive_mediatype": mediatype},
            )
        )
        # Search results often omit `runtime`; the chosen file's length is checked at resolve.
        records[-1]["max_video_seconds"] = limit
    return records


def pick_archive_file(files: list[dict], mediatype: str) -> str | None:
    """First derivative in a format the fingerprinting pipeline reads."""
    wanted = _ARCHIVE_FORMATS.get(mediatype, _ARCHIVE_FORMATS["movies"])
    for fmt in wanted:
        for f in files:
            if str(f.get("format") or "").strip().lower() == fmt and f.get("name"):
                return str(f["name"])
    return None


def _archive_file_fits(files: list[dict], name: str, limit: float) -> bool:
    """The picked video file is known to be at most `limit` seconds long."""
    for f in files:
        if f.get("name") == name:
            seconds = parse_runtime_seconds(f.get("length"))
            return seconds is not None and 0 < seconds <= limit
    return False


def fetch_internet_archive(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    query = rotating_choice(cfg, "queries", "query", "")
    if not query:
        logger.warning("Internet Archive source skipped: config.query is required", source_id=source.id)
        return []
    want = _candidates(cfg)
    with _client() as client:
        resp = client.get(
            ARCHIVE_SEARCH_URL,
            params={
                "q": query,
                "fl[]": ["identifier", "title", "creator", "downloads", "licenseurl", "mediatype", "runtime"],
                "sort[]": "downloads desc",
                "rows": want,
                "output": "json",
            },
        )
        resp.raise_for_status()
        docs = (resp.json().get("response") or {}).get("docs") or []
    return parse_archive_docs(source, docs)


def resolve_internet_archive(records: list[dict]) -> list[dict]:
    """Swap each kept item's page URL for a downloadable file. Items with none are dropped."""
    resolved = []
    with _client() as client:
        for record in records:
            meta = record["metadata"]
            identifier = meta.get("archive_identifier")
            try:
                resp = client.get(ARCHIVE_METADATA_URL.format(identifier=identifier))
                resp.raise_for_status()
                name = pick_archive_file(resp.json().get("files") or [], meta.get("archive_mediatype", "movies"))
            except httpx.HTTPError as exc:
                logger.warning("Internet Archive metadata lookup failed", identifier=identifier, error=str(exc))
                continue
            if not name:
                continue
            if meta.get("archive_mediatype", "movies") != "audio" and not _archive_file_fits(
                resp.json().get("files") or [], name, record.get("max_video_seconds") or SEED_MAX_VIDEO_SECONDS
            ):
                continue
            record["external_source_url"] = ARCHIVE_DOWNLOAD_URL.format(identifier=identifier, name=name)
            resolved.append(record)
    return resolved


Fetcher = Callable[[SourceConfig], list[dict]]

ADAPTERS: dict[str, tuple[Fetcher, Callable[[list[dict]], list[dict]] | None]] = {
    "openverse": (fetch_openverse, None),
    "wikimedia_commons": (fetch_wikimedia_commons, None),
    "internet_archive": (fetch_internet_archive, resolve_internet_archive),
}


class SeedSourceUnavailable(Exception):
    """The source refused or failed this poll; try it again later instead of next cycle."""


def discover_open_media(source: SourceConfig) -> list[dict]:
    adapter = ADAPTERS.get(source.adapter_type)
    if adapter is None or not source.enabled:
        return []
    fetch, finalize = adapter
    try:
        candidates = fetch(source)
    except httpx.HTTPError as exc:
        logger.warning("Seed source fetch failed", source_id=source.id, error=str(exc))
        raise SeedSourceUnavailable(str(exc)) from exc
    fraction = float(source_settings(source).get("top_fraction") or DEFAULT_TOP_FRACTION)
    kept = select_top(candidates, fraction)
    logger.info("Seed source ranked", source_id=source.id, candidates=len(candidates), kept=len(kept))
    return finalize(kept) if finalize else kept
