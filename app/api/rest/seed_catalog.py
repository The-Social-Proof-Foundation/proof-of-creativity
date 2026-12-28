"""Seed works other platforms may repost, for their publishing workers.

`GET /catalog` lists them, `POST /anchors` returns (or queues) the work's anchor MediaAsset that
reposts reference, and `GET /attribution/{post_id}` reports whether a post is linked to the work.

`/import` reads and edits the seed import controls (ramp, pause, per-source caps).

Service-to-service, signed with the key ring PoC and DripDrop already share for video source
access (`VIDEO_POC_HMAC_KEYS`): `X-Key-Id`, `X-Timestamp` and `X-Signature` =
HMAC-SHA256(secret, "<timestamp>.<METHOD> <path?query>\n<body>"). Binding the method and path
keeps a captured signature from being replayed against another route.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from app.discovery.store import DiscoveryStore
from app.services.dripdrop_video_client import _parse_key_ring

MAX_PAGE = 500
MAX_SKEW_SECONDS = 60


def signed_message(timestamp: str, method: str, path_and_query: str, body: bytes) -> bytes:
    return f"{timestamp}.{method.upper()} {path_and_query}\n".encode("utf-8") + body


def verify_service_signature(
    *,
    key_ring: dict[str, str],
    key_id: str,
    timestamp: str,
    signature: str,
    method: str,
    path_and_query: str,
    body: bytes,
    now: float | None = None,
) -> None:
    if not key_ring:
        raise HTTPException(status_code=503, detail="VIDEO_POC_HMAC_KEYS is not configured")
    secret = key_ring.get(key_id)
    if not secret or not timestamp or not signature:
        raise HTTPException(status_code=401, detail="missing or unknown signing key")
    try:
        skew = abs((time.time() if now is None else now) - int(timestamp))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="invalid timestamp") from exc
    if skew > MAX_SKEW_SECONDS:
        raise HTTPException(status_code=401, detail="timestamp skew")
    expected = hmac.new(
        secret.encode("utf-8"), signed_message(timestamp, method, path_and_query, body), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=401, detail="invalid signature")


async def require_service_signature(request: Request) -> None:
    path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    verify_service_signature(
        key_ring=_parse_key_ring(os.getenv("VIDEO_POC_HMAC_KEYS") or ""),
        key_id=request.headers.get("x-key-id", ""),
        timestamp=request.headers.get("x-timestamp", ""),
        signature=request.headers.get("x-signature", ""),
        method=request.method,
        path_and_query=path,
        body=await request.body(),
    )


router = APIRouter(prefix="/oracle/seed", tags=["seed-catalog"], dependencies=[Depends(require_service_signature)])


def _cursor(raw: str | None) -> tuple[datetime, str] | None:
    if not raw:
        return None
    try:
        stamp, asset_id = raw.split("|", 1)
        return datetime.fromisoformat(stamp), asset_id
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid cursor") from exc


def catalog_item(row: dict) -> dict:
    meta = row.get("canonical_metadata") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    return {
        "discovery_asset_id": row["discovery_asset_id"],
        "source": row.get("source"),
        "media_type": row["media_type"],
        "url": row["external_source_url"],
        "title": meta.get("title"),
        "creator_name": meta.get("creator_name"),
        "license": row.get("license"),
        "audio_category": meta.get("audio_category"),
        "license_url": meta.get("license_url"),
        "source_page_url": meta.get("source_page_url"),
        "popularity_score": row.get("popularity_score"),
        "slice_test_status": row.get("slice_test_status"),
    }


@router.get("/catalog")
async def list_catalog(
    cursor: str | None = Query(default=None, description="next_cursor from the previous page"),
    limit: int = Query(default=200, ge=1, le=MAX_PAGE),
):
    rows = DiscoveryStore().reusable_catalog(after=_cursor(cursor), limit=limit)
    next_cursor = None
    if len(rows) == limit:
        last = rows[-1]
        next_cursor = f"{last['updated_at'].isoformat()}|{last['discovery_asset_id']}"
    return {"items": [catalog_item(r) for r in rows], "next_cursor": next_cursor}


def seed_attribution_status(post: dict | None, composition: dict | None, anchor_id: str | None) -> str:
    """`attributed` once the post is synced with the anchor among its media assets and composition
    analysis has run; `unattributed` when the synced post does not reference the anchor."""
    if not post or not anchor_id:
        return "pending"
    ids = {str(a).lower() for a in (post.get("media_asset_ids") or []) if a}
    if anchor_id.lower() not in ids:
        return "unattributed"
    return "attributed" if composition else "pending"


@router.get("/attribution/{post_id}")
async def get_seed_attribution(
    post_id: str,
    discovery_asset_id: str = Query(...),
    network: str | None = Query(default=None),
):
    from app.api.rest.routes import _network_param
    from app.db.oracle_repository import (
        ChainPostRepository,
        CompositionAnalysisRepository,
        MediaAssetRepository,
    )

    net = _network_param(network)
    source = DiscoveryStore().match_rights(discovery_asset_id) or {}
    anchor = None
    if source.get("corpus_media_id"):
        anchor = MediaAssetRepository().find_by_corpus_media_id(net, str(source["corpus_media_id"]))
    anchor_id = str(anchor["asset_id"]) if anchor else None
    post = ChainPostRepository().get(net, post_id)
    composition = CompositionAnalysisRepository().latest_for_post(net, post_id)
    return {
        "network": net,
        "post_id": post_id,
        "discovery_asset_id": discovery_asset_id,
        "anchor_asset_id": anchor_id,
        "status": seed_attribution_status(post, composition, anchor_id),
        "composition_status": (composition or {}).get("composition_status"),
    }


class AnchorRequest(BaseModel):
    discovery_asset_id: str
    network: str | None = None


def anchor_job_key(discovery_asset_id: str) -> str:
    return f"seed:{discovery_asset_id}"


@router.post("/anchors")
async def request_seed_anchor(body: AnchorRequest):
    """The seed work's anchor MediaAsset id once registered; until then the request is queued for
    the oracle worker and `status` is `pending`. Posts reuse the anchor id, so a repost is
    recorded as a use of the original work, never as a new original by the poster."""
    from app.api.rest.routes import _network_param
    from app.db.oracle_repository import JobRepository, MediaAssetRepository

    net = _network_param(body.network)
    source = DiscoveryStore().match_rights(body.discovery_asset_id)
    if not source:
        raise HTTPException(status_code=404, detail="seed asset not found")
    if source.get("rights_class") != "open" or not source.get("corpus_media_id"):
        raise HTTPException(status_code=409, detail="seed asset is not a fingerprinted open-license work")
    existing = MediaAssetRepository().find_by_corpus_media_id(net, str(source["corpus_media_id"]))
    if existing:
        rights = existing.get("rights_json") or {}
        if isinstance(rights, str):
            rights = json.loads(rights)
        return {
            "status": "ready",
            "asset_id": str(existing["asset_id"]),
            "creators": list(existing.get("creators") or []),
            "usage_grants": list(rights.get("usage_grants") or []),
        }
    jobs = JobRepository()
    key = anchor_job_key(body.discovery_asset_id)
    if not jobs.has_active_job_for_post(net, "anchor_seed_asset", key):
        jobs.enqueue(
            net,
            key,
            job_type="anchor_seed_asset",
            payload={"discovery_asset_id": body.discovery_asset_id},
        )
    return {"status": "pending", "asset_id": None, "creators": [], "usage_grants": []}


# --- Seed import controls ---------------------------------------------------------------------


class ImportSettingsUpdate(BaseModel):
    paused: bool | None = None
    ramp_start: int | None = None
    ramp_per_day: int | None = None
    total_target: int | None = None
    max_failure_rate: float | None = None
    actor: str | None = None


class SourceControlsUpdate(BaseModel):
    enabled: bool | None = None
    trust_score: float | None = None
    max_assets: int | None = None
    clear_max_assets: bool = False


def _bounded_changes(body: ImportSettingsUpdate) -> dict:
    changes = {}
    for key, (low, high) in DiscoveryStore.IMPORT_SETTINGS.items():
        value = getattr(body, key)
        if value is None:
            continue
        if not low <= value <= high:
            raise HTTPException(status_code=400, detail=f"{key} must be between {low} and {high}")
        changes[key] = value
    if not changes:
        raise HTTPException(status_code=400, detail="no settings to change")
    return changes


def _import_overview() -> dict:
    from app.discovery.seed_ramp import SeedRampSettings, is_holding, ramp_cap

    store = DiscoveryStore()
    row = store.seed_import_settings()
    settings = SeedRampSettings.from_row(row)
    snapshot = store.seed_ramp_snapshot()
    return {
        "settings": {k: row[k] for k in ("paused", "ramp_start", "ramp_per_day", "total_target", "max_failure_rate")}
        | {"updated_by": row.get("updated_by"), "updated_at": row.get("updated_at")},
        "ramp": {
            "admitted": snapshot.admitted,
            "cap_today": ramp_cap(settings, snapshot.first_admitted_at, datetime.now().astimezone()),
            "started_at": snapshot.first_admitted_at,
            "recent_jobs": snapshot.recent_jobs,
            "recent_failed": snapshot.recent_failed,
            "holding": is_holding(settings, snapshot),
        },
        "sources": store.seed_source_stats(),
    }


@router.get("/import")
async def get_import_overview():
    return _import_overview()


@router.put("/import/settings")
async def put_import_settings(body: ImportSettingsUpdate):
    DiscoveryStore().update_seed_import_settings(_bounded_changes(body), (body.actor or "staff")[:128])
    return _import_overview()


@router.put("/import/sources/{source_id}")
async def put_source_controls(source_id: str, body: SourceControlsUpdate):
    if body.trust_score is not None and not 0.0 <= body.trust_score <= 1.0:
        raise HTTPException(status_code=400, detail="trust_score must be between 0 and 1")
    if body.max_assets is not None and not 0 <= body.max_assets <= 1_000_000:
        raise HTTPException(status_code=400, detail="max_assets must be between 0 and 1000000")
    updated = DiscoveryStore().update_source_controls(
        source_id,
        enabled=body.enabled,
        trust_score=body.trust_score,
        max_assets=body.max_assets,
        clear_max_assets=body.clear_max_assets,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="source not found")
    return _import_overview()
