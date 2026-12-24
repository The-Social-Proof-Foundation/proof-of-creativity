"""Seed-corpus adapters: popular open-license media and fingerprint-only archives.

Each adapter lists candidates with a popularity number from its own source, the most popular
`top_fraction` are kept, and the kept rows land as `pending` until someone approves them. Media
is only ever downloaded at embed time, to a temp file that is deleted after fingerprinting.

Source `config:` keys shared by every adapter:
  candidates    how many items to list before ranking (default 200)
  top_fraction  share of the ranked list to keep (default 0.15)
  auto_approve  skip review for this source (default false)
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable

import httpx
import structlog

from app.discovery.sources.config_loader import SourceConfig

logger = structlog.get_logger()

USER_AGENT = "proof-of-creativity-seed/1.0"
HTTP_TIMEOUT = 30.0
DEFAULT_CANDIDATES = 200
DEFAULT_TOP_FRACTION = 0.15

OPEN_LICENSES = frozenset({"cc0", "pdm", "by", "by-sa"})

OPENVERSE_URL = "https://api.openverse.org/v1/{media}/"
OPENVERSE_PAGE_SIZE = 20  # Anonymous Openverse requests are capped at 20 per page.
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
COMMONS_BATCH = 50
FREESOUND_SEARCH_URL = "https://freesound.org/apiv2/search/text/"
FREESOUND_PAGE_SIZE = 150
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_METADATA_URL = "https://archive.org/metadata/{identifier}"
ARCHIVE_DOWNLOAD_URL = "https://archive.org/download/{identifier}/{name}"

_ARCHIVE_FORMATS = {
    "movies": ("h.264", "mpeg4", "512kb mpeg4", "h.264 ia"),
    "audio": ("vbr mp3", "mp3", "128kbps mp3", "ogg vorbis"),
}


def _client() -> httpx.Client:
    return httpx.Client(timeout=HTTP_TIMEOUT, follow_redirects=True, headers={"User-Agent": USER_AGENT})


def source_settings(source: SourceConfig) -> dict[str, Any]:
    cfg = source.raw.get("config") or {}
    return cfg if isinstance(cfg, dict) else {}


def _candidates(cfg: dict) -> int:
    return max(1, int(cfg.get("candidates") or DEFAULT_CANDIDATES))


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
) -> dict:
    cfg = source_settings(source)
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
        "creator_x_handle": None,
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
                extra={"provider": item.get("provider") or item.get("source")},
            )
        )
    return records


def fetch_openverse(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    media = "audio" if str(cfg.get("media") or "images").startswith("audio") else "images"
    want = _candidates(cfg)
    licenses = ",".join(cfg.get("licenses") or sorted(OPEN_LICENSES))
    records: list[dict] = []
    with _client() as client:
        page = 1
        while len(records) < want:
            resp = client.get(
                OPENVERSE_URL.format(media=media),
                params={
                    "q": cfg.get("query") or "",
                    "license": licenses,
                    "page_size": OPENVERSE_PAGE_SIZE,
                    "page": page,
                },
            )
            resp.raise_for_status()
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
    """Popularity is how many wiki pages, across all languages, use the file."""
    records = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("url")
        mime = str(info.get("mime") or "")
        if not url or not mime.split("/", 1)[0] in ("image", "audio", "video"):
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
            )
        )
    return records


def fetch_wikimedia_commons(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    category = str(cfg.get("category") or "Featured pictures on Wikimedia Commons")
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
        "iiprop": "url|mime|extmetadata",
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


# --- Freesound -------------------------------------------------------------------------------


def parse_freesound_results(source: SourceConfig, results: list[dict]) -> list[dict]:
    """Popularity is download count, nudged by rating. Previews are used: originals need OAuth."""
    records = []
    for item in results:
        previews = item.get("previews") or {}
        url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
        if not url:
            continue
        downloads = float(item.get("num_downloads") or 0)
        rating = float(item.get("avg_rating") or 0)
        license_code = normalize_license(item.get("license"))
        records.append(
            _record(
                source,
                url=url,
                media_type="audio",
                title=item.get("name"),
                creator_name=item.get("username"),
                license_code=license_code,
                license_url=item.get("license"),
                popularity=downloads * (1 + rating / 10),
                page_url=f"https://freesound.org/s/{item['id']}/" if item.get("id") else None,
            )
        )
    return records


def fetch_freesound(source: SourceConfig) -> list[dict]:
    token = os.getenv("FREESOUND_API_KEY", "").strip()
    if not token:
        logger.warning("Freesound source skipped: FREESOUND_API_KEY is not set", source_id=source.id)
        return []
    cfg = source_settings(source)
    want = _candidates(cfg)
    records: list[dict] = []
    with _client() as client:
        page = 1
        while len(records) < want:
            resp = client.get(
                FREESOUND_SEARCH_URL,
                params={
                    "query": cfg.get("query") or "",
                    "filter": cfg.get("filter") or 'license:("Creative Commons 0" OR "Attribution")',
                    "sort": "downloads_desc",
                    "fields": "id,name,username,license,previews,num_downloads,avg_rating",
                    "page_size": min(FREESOUND_PAGE_SIZE, want),
                    "page": page,
                    "token": token,
                },
            )
            resp.raise_for_status()
            body = resp.json()
            records.extend(parse_freesound_results(source, body.get("results") or []))
            if not body.get("next"):
                break
            page += 1
    return records[:want]


# --- Internet Archive (public domain collections and Vine uploads) ---------------------------


def parse_archive_docs(source: SourceConfig, docs: list[dict]) -> list[dict]:
    """Popularity is download count. The playable file is found later, only for kept items."""
    records = []
    for doc in docs:
        identifier = doc.get("identifier")
        if not identifier:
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
    return records


def pick_archive_file(files: list[dict], mediatype: str) -> str | None:
    """First derivative in a format the fingerprinting pipeline reads."""
    wanted = _ARCHIVE_FORMATS.get(mediatype, _ARCHIVE_FORMATS["movies"])
    for fmt in wanted:
        for f in files:
            if str(f.get("format") or "").strip().lower() == fmt and f.get("name"):
                return str(f["name"])
    return None


def fetch_internet_archive(source: SourceConfig) -> list[dict]:
    cfg = source_settings(source)
    query = cfg.get("query")
    if not query:
        logger.warning("Internet Archive source skipped: config.query is required", source_id=source.id)
        return []
    want = _candidates(cfg)
    with _client() as client:
        resp = client.get(
            ARCHIVE_SEARCH_URL,
            params={
                "q": query,
                "fl[]": ["identifier", "title", "creator", "downloads", "licenseurl", "mediatype"],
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
            record["external_source_url"] = ARCHIVE_DOWNLOAD_URL.format(identifier=identifier, name=name)
            resolved.append(record)
    return resolved


Fetcher = Callable[[SourceConfig], list[dict]]

ADAPTERS: dict[str, tuple[Fetcher, Callable[[list[dict]], list[dict]] | None]] = {
    "openverse": (fetch_openverse, None),
    "wikimedia_commons": (fetch_wikimedia_commons, None),
    "freesound": (fetch_freesound, None),
    "internet_archive": (fetch_internet_archive, resolve_internet_archive),
}


def discover_open_media(source: SourceConfig) -> list[dict]:
    adapter = ADAPTERS.get(source.adapter_type)
    if adapter is None or not source.enabled:
        return []
    fetch, finalize = adapter
    try:
        candidates = fetch(source)
    except httpx.HTTPError as exc:
        logger.warning("Seed source fetch failed", source_id=source.id, error=str(exc))
        return []
    fraction = float(source_settings(source).get("top_fraction") or DEFAULT_TOP_FRACTION)
    kept = select_top(candidates, fraction)
    logger.info("Seed source ranked", source_id=source.id, candidates=len(candidates), kept=len(kept))
    return finalize(kept) if finalize else kept
