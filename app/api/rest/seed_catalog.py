"""Seed works any platform may repost: a public, read-only catalog.

Only open-licensed (cc0, pdm, by, by-sa), fingerprinted, non-duplicate seed works that PoC has
registered on chain are listed, each with its anchor MediaAsset id and the credit its license asks
for. A platform reposts a work by creating an ordinary post that lists that id in
`media_asset_ids`; PoC reads the post from the chain like any other, so there is nothing to call
and no key to hold.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.discovery.store import DiscoveryStore
from app.services.media_asset_submission import SEED_PUBLIC_DOMAIN_LICENSES

MAX_PAGE = 500

router = APIRouter(prefix="/oracle/seed", tags=["seed-catalog"])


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
        "anchor_asset_id": row["anchor_asset_id"],
        "source": row.get("source"),
        "media_type": row["media_type"],
        "url": row["external_source_url"],
        "title": meta.get("title"),
        "creator_name": meta.get("creator_name"),
        "license": row.get("license"),
        # Owned by the public-domain address: posts that use it keep all their earnings.
        "public_domain": str(row.get("license") or "").lower() in SEED_PUBLIC_DOMAIN_LICENSES,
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
    network: str | None = Query(default=None),
    order: Literal["asc", "desc"] = Query(default="asc", description="desc lists the newest first"),
):
    from app.api.rest.routes import _network_param

    rows = DiscoveryStore().reusable_catalog(
        network=_network_param(network), after=_cursor(cursor), limit=limit, newest_first=order == "desc"
    )
    next_cursor = None
    if len(rows) == limit:
        last = rows[-1]
        next_cursor = f"{last['updated_at'].isoformat()}|{last['discovery_asset_id']}"
    return {"items": [catalog_item(r) for r in rows], "next_cursor": next_cursor}


MAX_OWNER_IDS = 200


@router.get("/owners")
async def list_owners(
    ids: str = Query(..., description="Comma-separated discovery_asset_id values"),
    network: str | None = Query(default=None),
):
    """Who each work is credited to: the creator's X handle and their vault, once created."""
    from app.api.rest.routes import _network_param

    wanted = [i.strip() for i in ids.split(",") if i.strip()][:MAX_OWNER_IDS]
    rows = DiscoveryStore().seed_owners(_network_param(network), wanted)
    return {"owners": rows}


@router.get("/stats")
async def registry_stats(network: str | None = Query(default=None)):
    """Public registry totals: works fingerprinted, registered on chain, and creator vaults."""
    from app.api.rest.routes import _network_param

    return DiscoveryStore().seed_registry_counts(_network_param(network))
