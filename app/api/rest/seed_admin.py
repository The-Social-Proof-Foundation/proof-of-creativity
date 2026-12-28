"""Admin controls for the seed corpus: review sources, assets and creators, then create vaults.

Every request must be signed by a wallet that holds the on-chain `PoCAdminCap`; see
`app/services/poc_admin_auth.py`. `scripts/seed_admin.py` signs and sends them.
"""

from __future__ import annotations

import asyncio
from typing import Literal

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.chain.networks import active_networks, load_network_profile
from app.discovery.store import DiscoveryStore
from app.discovery.tiktok import canonical_tiktok_handle
from app.services.poc_admin_auth import (
    AdminAuthError,
    AdminAuthUnavailable,
    admin_message,
    verify_admin_request,
)
from app.services.seed_vaults import provision_seed_vaults

logger = structlog.get_logger()

MAX_PAGE = 500
MAX_VAULTS_PER_CALL = 100


async def require_poc_admin(
    request: Request,
    x_admin_address: str = Header(default=""),
    x_admin_timestamp: str = Header(default=""),
    x_admin_signature: str = Header(default=""),
) -> str:
    """Let in only a wallet that signed this exact request and holds the PoCAdminCap."""
    if not (x_admin_address and x_admin_signature and x_admin_timestamp.isdecimal()):
        raise HTTPException(status_code=401, detail="Sign this request with the wallet that holds the PoCAdminCap")
    network = _admin_network(request.query_params.get("network"))
    query = request.url.query
    timestamp_ms = int(x_admin_timestamp[:20])
    message = admin_message(
        network=network,
        method=request.method,
        path=f"{request.url.path}?{query}" if query else request.url.path,
        body=await request.body(),
        timestamp_ms=timestamp_ms,
    )
    try:
        admin = await asyncio.to_thread(
            verify_admin_request,
            load_network_profile(network),
            message=message,
            address=x_admin_address,
            signature=x_admin_signature,
            timestamp_ms=timestamp_ms,
        )
    except AdminAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except AdminAuthUnavailable as exc:
        logger.error("PoC admin check unavailable", network=network, error=str(exc))
        raise HTTPException(status_code=503, detail="Could not check admin access on chain. Try again.") from exc
    logger.info("PoC admin request", admin=admin, network=network, method=request.method, path=request.url.path)
    return admin


def _admin_network(requested: str | None) -> str:
    """The network whose cap counts: the one being acted on, so a testnet admin can't act on mainnet."""
    networks = active_networks()
    if requested and requested not in networks:
        raise HTTPException(status_code=400, detail="That network is not active on this server")
    return requested or networks[0]


router = APIRouter(prefix="/oracle/admin/seed", tags=["seed-admin"], dependencies=[Depends(require_poc_admin)])
store = DiscoveryStore()

ReviewStatus = Literal["pending", "approved", "rejected"]


class SourceUpdate(BaseModel):
    enabled: bool | None = None
    trust_score: float | None = Field(default=None, ge=0, le=1)


class AssetReview(BaseModel):
    action: Literal["approve", "reject", "pending"]
    creator_x_handle: str | None = None


class CreatorCreate(BaseModel):
    x_handle: str
    display_name: str | None = None
    tiktok_handle: str | None = None
    aliases: list[str] | None = None


class CreatorReview(BaseModel):
    action: Literal["approve", "reject", "pending"]
    display_name: str | None = None
    tiktok_handle: str | None = None
    aliases: list[str] | None = None


_STATUS = {"approve": "approved", "reject": "rejected", "pending": "pending"}


@router.get("/sources")
async def list_sources():
    return {"sources": store.list_sources()}


@router.patch("/sources/{source_id}")
async def update_source(source_id: str, body: SourceUpdate):
    if not store.update_source(source_id, enabled=body.enabled, trust_score=body.trust_score):
        raise HTTPException(status_code=404, detail="Source not found")
    return {"ok": True}


@router.get("/assets")
async def list_assets(
    review_status: ReviewStatus | None = Query(default="pending"),
    source_id: str | None = None,
    limit: int = Query(default=100, ge=1, le=MAX_PAGE),
    offset: int = Query(default=0, ge=0),
):
    return {
        "assets": store.list_review_assets(
            review_status=review_status, source_id=source_id, limit=limit, offset=offset
        )
    }


@router.post("/assets/{asset_id}/review")
async def review_asset(asset_id: str, body: AssetReview):
    status = _STATUS[body.action]
    if not store.set_asset_review(asset_id, status):
        raise HTTPException(status_code=404, detail="Asset not found")
    if body.creator_x_handle:
        candidate_id = store.resolve_or_create_candidate(creator_x_handle=body.creator_x_handle)
        if candidate_id:
            store.attach_creator(asset_id, candidate_id)
    job_id = None
    if status == "approved":
        # Approval is what lets the worker fetch, fingerprint and delete the media.
        job_id = store.enqueue_embed_job(asset_id, priority_score=1000)
    return {"asset_id": asset_id, "review_status": status, "embed_job_id": job_id}


@router.get("/creators")
async def list_creators(
    review_status: ReviewStatus | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=MAX_PAGE),
    offset: int = Query(default=0, ge=0),
):
    return {"creators": store.list_creators(review_status=review_status, limit=limit, offset=offset)}


@router.post("/creators")
async def create_creator(body: CreatorCreate):
    candidate_id = store.resolve_or_create_candidate(creator_x_handle=body.x_handle)
    if not candidate_id:
        raise HTTPException(status_code=400, detail="x_handle is required")
    store.update_creator(
        candidate_id,
        display_name=body.display_name,
        tiktok_handle=canonical_tiktok_handle(body.tiktok_handle),
        aliases=body.aliases,
    )
    return {"creator_id": candidate_id}


@router.post("/creators/{creator_id}/review")
async def review_creator(creator_id: str, body: CreatorReview):
    updated = store.update_creator(
        creator_id,
        review_status=_STATUS[body.action],
        display_name=body.display_name,
        tiktok_handle=canonical_tiktok_handle(body.tiktok_handle),
        aliases=body.aliases,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Creator not found")
    return {"creator_id": creator_id, "review_status": _STATUS[body.action]}


@router.post("/vaults/provision")
async def provision_vaults(
    network: str | None = None,
    limit: int = Query(default=20, ge=1, le=MAX_VAULTS_PER_CALL),
):
    return await provision_seed_vaults(network or active_networks()[0], limit)


# --- Seed import controls (ramp, pause, per-source caps) ----------------------------------------


class ImportSettingsUpdate(BaseModel):
    paused: bool | None = None
    ramp_start: int | None = None
    ramp_per_day: int | None = None
    total_target: int | None = None
    max_failure_rate: float | None = None


class SourceControlsUpdate(BaseModel):
    enabled: bool | None = None
    trust_score: float | None = Field(default=None, ge=0, le=1)
    max_assets: int | None = Field(default=None, ge=0, le=1_000_000)
    clear_max_assets: bool = False


def import_overview(network: str) -> dict:
    from datetime import datetime, timezone

    from app.discovery.seed_ramp import SeedRampSettings, is_holding, ramp_cap

    row = store.seed_import_settings()
    settings = SeedRampSettings.from_row(row)
    snapshot = store.seed_ramp_snapshot()
    return {
        "network": network,
        "settings": {
            k: row.get(k)
            for k in ("paused", "ramp_start", "ramp_per_day", "total_target", "max_failure_rate", "updated_by", "updated_at")
        },
        "ramp": {
            "admitted": snapshot.admitted,
            "cap_today": ramp_cap(settings, snapshot.first_admitted_at, datetime.now(timezone.utc)),
            "started_at": snapshot.first_admitted_at,
            "recent_jobs": snapshot.recent_jobs,
            "recent_failed": snapshot.recent_failed,
            "holding": is_holding(settings, snapshot),
        },
        "registry": store.seed_registry_counts(network),
        "sources": store.seed_source_stats(),
    }


@router.get("/import")
async def get_import(network: str | None = None):
    return import_overview(_admin_network(network))


@router.put("/import/settings")
async def put_import_settings(body: ImportSettingsUpdate, network: str | None = None, admin: str = Depends(require_poc_admin)):
    changes = {}
    for key, (low, high) in DiscoveryStore.IMPORT_SETTINGS.items():
        value = getattr(body, key)
        if value is None:
            continue
        if not low <= value <= high:
            raise HTTPException(status_code=400, detail=f"{key} must be between {low} and {high}")
        changes[key] = value
    if not changes:
        raise HTTPException(status_code=400, detail="No settings to change")
    store.update_seed_import_settings(changes, admin)
    return import_overview(_admin_network(network))


@router.put("/import/sources/{source_id}")
async def put_import_source(source_id: str, body: SourceControlsUpdate, network: str | None = None):
    if not store.update_source_controls(
        source_id,
        enabled=body.enabled,
        trust_score=body.trust_score,
        max_assets=body.max_assets,
        clear_max_assets=body.clear_max_assets,
    ):
        raise HTTPException(status_code=404, detail="Source not found")
    return import_overview(_admin_network(network))
