"""REST routes for oracle status and proof retrieval."""

from __future__ import annotations

import asyncio
import hmac
import os
import json
import time

from fastapi import APIRouter, HTTPException, Query, Request
from psycopg2 import extras
from pydantic import BaseModel

from app.core.database import get_db_connection

from app.chain.networks import SUPPORTED_NETWORKS, active_networks, load_network_profile
from app.db.oracle_repository import (
    AttestationRepository,
    ChainPostRepository,
    CheckpointRepository,
    CompositionAnalysisRepository,
    ConfigCacheRepository,
    DerivativeEdgeRepository,
    JobRepository,
    MediaAssetRepository,
    MediaAssetUsageRepository,
    MediaAssetRightsBundleRepository,
    PostEnforcementSnapshotRepository,
    UsernameBeneficiaryRepository,
)
from app.chain.grpc_client import (
    resolve_checkpoint_stream_id,
    resolve_event_stream_id,
    resolve_sync_mode,
)
from app.chain.grpc_v2_client import GrpcV2Client
from app.network_config import get_settings, load_network_profile
from app.services.indexer_graphql_client import fetch_media_asset, fetch_post_playback_policy
from app.chain.bcs_media_asset_claims import split_claims_and_grants_bcs
from app.services.rights_resolution import (
    RightsResolutionError,
    commitment_for_resolution,
    resolve_rights_target,
    resolve_x_handle_target,
)
from app.services.media_asset_rights_governance_submission import (
    build_finalize_media_asset_rights_governance_move_call,
    build_implement_media_asset_rights_move_call,
)
from app.services.derivative_graph_submission import (
    build_derivative_finalize_ptb,
    build_original_finalize_ptb,
    ParentEdgeInput,
    PendingAssetInput,
)
from app.services.myso_client import init_myso_client
from app.services.poc_utils import mysocial_readiness_payload
from app.workers.in_process import workers_in_api_enabled
from app.discovery.identity import identity_hash_from_x_handle
from app.services.identity_verification_client import IdentityVerificationClient
from app.services.poc_identity import resolve_identity_verifier_mode

router = APIRouter(prefix="/oracle", tags=["oracle"])

posts_repo = ChainPostRepository()
checkpoints_repo = CheckpointRepository()
jobs_repo = JobRepository()
attestations_repo = AttestationRepository()
config_repo = ConfigCacheRepository()
beneficiaries_repo = UsernameBeneficiaryRepository()
media_assets_repo = MediaAssetRepository()
media_usages_repo = MediaAssetUsageRepository()
composition_repo = CompositionAnalysisRepository()
derivative_edges_repo = DerivativeEdgeRepository()
post_enforcement_repo = PostEnforcementSnapshotRepository()
rights_bundles_repo = MediaAssetRightsBundleRepository()


class BeneficiaryClaimRequest(BaseModel):
    claimant_address: str
    beneficiary_id: str | None = None
    attested_x_handle: str | None = None
    display_name: str = ""
    bio: str = ""
    profile_picture_url: str = ""
    cover_photo_url: str = ""
    oauth_token: str | None = None
    session_jwt: str | None = None


class PocClaimOAuthStartRequest(BaseModel):
    claimant_address: str
    beneficiary_id: str
    # App URL the identity service's result page returns to (closes an in-app sign-in sheet).
    return_to: str | None = None


class BeneficiaryTransferProposalRequest(BaseModel):
    verified_wallet: str
    recipient_address: str
    beneficiary_id: str


def _network_param(network: str | None) -> str:
    if network:
        return network
    return active_networks()[0]


@router.get("/networks")
async def list_networks():
    settings = get_settings()
    return {
        "supported": list(SUPPORTED_NETWORKS),
        "active": active_networks(),
        "default": settings.myso_network,
    }


@router.get("/sync/status")
async def sync_status(network: str | None = Query(default=None)):
    net = _network_param(network)
    profile = load_network_profile(net)
    stream_id = resolve_checkpoint_stream_id(profile)
    package_id = resolve_event_stream_id(profile)
    sync_mode = resolve_sync_mode(profile)
    cp = checkpoints_repo.get(net, stream_id) or {}
    checkpoint = int(cp.get("checkpoint_sequence") or 0)
    chain_tip = 0
    lag = 0

    if sync_mode != "mock":
        try:
            client = GrpcV2Client(profile)
            try:
                chain_tip = client.get_chain_tip()
                lag = max(0, chain_tip - checkpoint) if chain_tip else 0
            finally:
                client.close()
        except Exception:
            pass

    return {
        "network": net,
        "stream_id": stream_id,
        "package_id": package_id,
        "sync_mode": sync_mode,
        "checkpoint": checkpoint,
        "chain_tip": chain_tip,
        "last_transaction_digest": cp.get("last_transaction_digest"),
        "pending_jobs": jobs_repo.pending_count(net),
        "lag_checkpoints": lag,
        "lag": lag,
        "highest_indexed_checkpoint": chain_tip,
        "last_event_at": cp.get("updated_at"),
        "mock_mode": profile.grpc_sync.mock_mode,
        "workers_in_api": workers_in_api_enabled(),
    }


@router.get("/posts/{post_id}")
async def get_post(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    post = posts_repo.get(net, post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    return post


@router.get("/posts/{post_id}/proof")
async def get_proof(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    post = posts_repo.get(net, post_id)
    if not post or not post.get("proof_bundle_uri"):
        raise HTTPException(status_code=404, detail="Proof bundle not found")
    uri = post["proof_bundle_uri"]
    if uri.startswith("file://"):
        from pathlib import Path

        path = Path(uri.replace("file://", ""))
        if not path.exists():
            raise HTTPException(status_code=404, detail="Proof file missing")
        return json.loads(path.read_text(encoding="utf-8"))
    return {"proof_bundle_uri": uri}


@router.get("/posts/{post_id}/similarity")
async def get_post_similarity(post_id: str, network: str | None = Query(default=None)):
    """Perceptual-hash and embedding scores computed when this post was registered."""
    net = _network_param(network)
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT sm.match_type, sm.similarity_score, sm.confidence_level, sm.match_media_id,
                       og.post_id AS original_post_id, cp.creator_address AS original_owner
                FROM media_post_links mpl
                JOIN similarity_matches sm ON sm.query_media_id = mpl.media_id
                LEFT JOIN LATERAL (
                    SELECT post_id, created_at
                    FROM media_post_links earlier
                    WHERE earlier.network = mpl.network AND earlier.media_id = sm.match_media_id
                    ORDER BY earlier.created_at ASC
                    LIMIT 1
                ) og ON true
                LEFT JOIN chain_posts cp
                    ON cp.network = mpl.network AND cp.post_id = og.post_id
                WHERE mpl.network = %s AND mpl.post_id = %s
                ORDER BY og.created_at ASC NULLS LAST, sm.similarity_score DESC
                LIMIT 50
                """,
                (net, post_id),
            )
            rows = [dict(row) for row in cur.fetchall()]
    for row in rows:
        row["similarity_score"] = float(row["similarity_score"])
    return {"network": net, "post_id": post_id, "matches": rows}


@router.get("/posts/{post_id}/matches")
async def get_matches(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    attestations = attestations_repo.list_for_post(net, post_id)
    return {"network": net, "post_id": post_id, "attestations": attestations}


@router.get("/assets/{asset_id}")
async def get_asset(asset_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    asset = media_assets_repo.get(net, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    return {"network": net, "asset": asset}


@router.get("/assets/{asset_id}/usages")
async def get_asset_usages(asset_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    usages = media_usages_repo.list_for_asset(net, asset_id)
    return {"network": net, "asset_id": asset_id, "usages": usages}


@router.get("/posts/{post_id}/manifest")
async def get_post_manifest(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    record = composition_repo.latest_for_post(net, post_id)
    if not record:
        raise HTTPException(status_code=404, detail="Composition manifest not found")
    return {"network": net, "post_id": post_id, "composition": record}


@router.get("/beneficiaries/{identity_hash}")
async def get_beneficiary(identity_hash: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    record = beneficiaries_repo.get(net, identity_hash)
    if not record:
        raise HTTPException(status_code=404, detail="Beneficiary not found")
    return record


@router.get("/config")
async def get_config(network: str | None = Query(default=None)):
    net = _network_param(network)
    cached = config_repo.get(net)
    if cached:
        return {"network": net, "config": cached, "source": "cache"}
    profile = load_network_profile(net)
    from app.chain.rpc_client import TransactionSubmitter

    submitter = TransactionSubmitter(net)
    cfg = submitter.get_poc_config()
    config_repo.set(net, cfg)
    return {"network": net, "config": cfg, "source": "rpc"}


@router.get("/chain/beneficiary-vault")
async def get_beneficiary_vault(
    beneficiary: str = Query(...),
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    profile = load_network_profile(net)
    from app.services.poc_chain_helpers import resolve_beneficiary_vault_id

    vault_id = resolve_beneficiary_vault_id(profile, beneficiary)
    return {"network": net, "beneficiary": beneficiary, "vault_id": vault_id}


@router.get("/chain/username-beneficiary/{beneficiary_id}")
async def get_username_beneficiary_on_chain(
    beneficiary_id: str,
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    profile = load_network_profile(net)
    from app.services.poc_chain_helpers import fetch_username_beneficiary_fields

    fields = fetch_username_beneficiary_fields(profile, beneficiary_id)
    return {"network": net, "beneficiary_id": beneficiary_id, "fields": fields}


async def _wait_for_job(job_id: str, timeout_sec: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        job = jobs_repo.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        status = job.get("status")
        if status in ("completed", "failed"):
            return job
        await asyncio.sleep(0.5)
    raise HTTPException(status_code=504, detail=f"Job {job_id} did not complete within {timeout_sec}s")


def _authorize_poc_transfer_request(request: Request, wallet: str) -> str | None:
    """Accept the user's wallet session or the authenticated MySo server bridge."""
    session_jwt = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if session_jwt:
        return session_jwt
    expected = os.getenv("MYSO_POC_MCP_SERVICE_SECRET", "").strip()
    supplied = request.headers.get("X-MySo-PoC-Service-Key", "").strip()
    if len(expected.encode("utf-8")) >= 32 and supplied and hmac.compare_digest(expected, supplied):
        return None
    raise HTTPException(status_code=401, detail="Authenticated MySo wallet session or service bridge required")


@router.get("/beneficiaries/{identity_hash}/claim/status")
@router.get("/beneficiaries/{identity_hash}/transfer/status")
async def get_claim_status(
    identity_hash: str,
    request: Request,
    claimant_address: str = Query(...),
    beneficiary_id: str | None = Query(default=None),
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    wallet = claimant_address.strip()
    if not wallet:
        raise HTTPException(status_code=400, detail="claimant_address is required")

    record = beneficiaries_repo.get(net, identity_hash)
    claimable = bool(record and record.get("provision_tx_digest") and not record.get("claim_tx_digest"))
    required_x_handle = (record or {}).get("username")

    session_jwt = _authorize_poc_transfer_request(request, wallet)
    mode = resolve_identity_verifier_mode(net)
    oauth_required = mode in ("myso-identity", "myso_identity", "identity-verification")
    oauth_complete = False
    authorize_url = None
    attested_x_handle = None

    if oauth_required:
        client = IdentityVerificationClient()
        if client.enabled:
            try:
                status = client.get_claim_status_sync(
                    identity_hash=identity_hash,
                    wallet=wallet,
                    session_jwt=session_jwt,
                    beneficiary_id=beneficiary_id,
                )
                oauth_required = status.oauth_required
                oauth_complete = status.oauth_complete
                authorize_url = status.authorize_url
                attested_x_handle = status.attested_x_handle
                if beneficiary_id and status.beneficiary_id != beneficiary_id.lower():
                    oauth_required = True
                    oauth_complete = False
                    attested_x_handle = None
            except Exception as exc:
                oauth_required = True
                authorize_url = None
                attested_x_handle = None
                oauth_complete = False
                _ = exc

    return {
        "network": net,
        "identity_hash": identity_hash,
        "claimable": claimable,
        "oauth_required": oauth_required,
        "oauth_complete": oauth_complete,
        "required_x_handle": required_x_handle,
        "authorize_url": authorize_url,
        "attested_x_handle": attested_x_handle,
        "claim_outcome": ((record or {}).get("metadata") or {}).get("claim_outcome"),
        "beneficiary": record,
    }


@router.post("/beneficiaries/{identity_hash}/claim/oauth/start")
@router.post("/beneficiaries/{identity_hash}/transfer/oauth/start")
async def start_claim_oauth(
    identity_hash: str,
    request: Request,
    body: PocClaimOAuthStartRequest,
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    session_jwt = _authorize_poc_transfer_request(request, body.claimant_address.strip())

    client = IdentityVerificationClient()
    if not client.enabled:
        raise HTTPException(status_code=503, detail="identity verification service not configured")

    authorize_url = await client.connect_for_poc_claim(
        identity_hash=identity_hash,
        beneficiary_id=body.beneficiary_id,
        wallet=body.claimant_address,
        session_jwt=session_jwt,
        return_to=body.return_to,
    )
    return {
        "network": net,
        "identity_hash": identity_hash,
        "authorize_url": authorize_url,
    }


@router.post("/beneficiaries/{identity_hash}/claim")
async def enqueue_claim(
    identity_hash: str,
    request: Request,
    body: BeneficiaryClaimRequest | None = None,
    claimant_address: str | None = Query(default=None),
    sync: bool = Query(default=False, description="Wait for job completion (e2e)"),
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    claim_body = body or BeneficiaryClaimRequest(claimant_address=claimant_address or "")
    wallet = (claim_body.claimant_address or claimant_address or "").strip()
    if not wallet:
        raise HTTPException(status_code=400, detail="claimant_address is required")

    mode = resolve_identity_verifier_mode(net)
    if (
        net in ("testnet", "mainnet")
        and claim_body.oauth_token
        and os.getenv("ALLOW_LEGACY_OAUTH_TOKEN", "").strip().lower() not in ("1", "true", "yes")
    ):
        raise HTTPException(
            status_code=400,
            detail="raw oauth_token is disabled; use session JWT with myso-identity-verification",
        )

    mock_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower().startswith("x-poc-mock-")
    }
    session_jwt = (
        claim_body.session_jwt
        or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        or None
    )

    payload = {
        "identity_hash": identity_hash,
        "claimant_address": wallet,
        "beneficiary_id": claim_body.beneficiary_id,
        "attested_x_handle": claim_body.attested_x_handle,
        "display_name": claim_body.display_name,
        "bio": claim_body.bio,
        "profile_picture_url": claim_body.profile_picture_url,
        "cover_photo_url": claim_body.cover_photo_url,
        "oauth_token": claim_body.oauth_token if mode in ("x-oauth", "x_oauth", "oauth") else None,
        "session_jwt": session_jwt,
        "mock_headers": mock_headers,
    }
    job_id = jobs_repo.enqueue(
        net,
        post_id=f"claim:{identity_hash}",
        job_type="claim_beneficiary",
        payload=payload,
    )
    if not sync:
        return {"network": net, "job_id": job_id, "status": "queued"}

    job = await _wait_for_job(job_id)
    if job.get("status") == "failed":
        raise HTTPException(status_code=500, detail=job.get("last_error") or "claim job failed")
    record = beneficiaries_repo.get(net, identity_hash) or {}
    payload = job.get("payload") or {}
    if isinstance(payload, str):
        payload = json.loads(payload)
    job_result = payload.get("result") if isinstance(payload, dict) else None
    if isinstance(job_result, str):
        job_result = json.loads(job_result)
    claim_tx = record.get("claim_tx_digest") or (job_result or {}).get("tx_digest")
    return {
        "network": net,
        "job_id": job_id,
        "status": "completed",
        "claim_tx_digest": claim_tx,
        # profile_created | username_reserved (+ profile_id / reserved_for / linked_wallet)
        "claim_outcome": (record.get("metadata") or {}).get("claim_outcome"),
        "beneficiary": record,
    }


@router.post("/beneficiaries/{identity_hash}/transfer-proposal")
async def enqueue_beneficiary_transfer_proposal(
    identity_hash: str,
    request: Request,
    body: BeneficiaryTransferProposalRequest,
    sync: bool = Query(default=False, description="Wait for oracle proposal submission"),
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    session_jwt = _authorize_poc_transfer_request(request, body.verified_wallet.strip())
    if not body.recipient_address.strip() or not body.verified_wallet.strip():
        raise HTTPException(status_code=400, detail="verified_wallet and recipient_address are required")
    identity_client = IdentityVerificationClient()
    if not identity_client.enabled:
        raise HTTPException(status_code=503, detail="identity verification service not configured")
    try:
        attestation = identity_client.attest_for_beneficiary_transfer_sync(
            identity_hash=identity_hash,
            beneficiary_id=body.beneficiary_id,
            wallet=body.verified_wallet.strip(),
            recipient=body.recipient_address.strip(),
            session_jwt=session_jwt,
        )
    except Exception as exc:
        raise HTTPException(status_code=403, detail=f"identity verification failed: {exc}") from exc
    job_id = jobs_repo.enqueue(
        net,
        post_id=f"beneficiary-transfer:{identity_hash}",
        job_type="propose_beneficiary_transfer",
        payload={
            "identity_hash": identity_hash,
            "beneficiary_id": body.beneficiary_id,
            "verified_wallet": body.verified_wallet.strip(),
            "recipient_address": body.recipient_address.strip(),
            "attested_x_handle": attestation.attested_x_handle,
            "evidence_hash": attestation.evidence_hash,
        },
    )
    if not sync:
        return {"network": net, "job_id": job_id, "status": "queued"}
    job = await _wait_for_job(job_id)
    if job.get("status") == "failed":
        raise HTTPException(status_code=500, detail=job.get("last_error") or "transfer proposal failed")
    return {"network": net, "job_id": job_id, "status": "completed", "result": (job.get("payload") or {}).get("result")}


@router.get("/beneficiary-transfer-jobs/{job_id}")
async def get_beneficiary_transfer_job(
    job_id: str,
    request: Request,
    identity_hash: str = Query(...),
    verified_wallet: str = Query(...),
):
    session_jwt = _authorize_poc_transfer_request(request, verified_wallet)
    identity_client = IdentityVerificationClient()
    if not identity_client.enabled:
        raise HTTPException(status_code=503, detail="identity verification service not configured")
    try:
        identity_client.get_claim_status_sync(
            identity_hash=identity_hash,
            wallet=verified_wallet,
            session_jwt=session_jwt,
        )
    except Exception as exc:
        raise HTTPException(status_code=403, detail="wallet session could not be verified") from exc
    job = jobs_repo.get(job_id)
    if not job or job.get("job_type") != "propose_beneficiary_transfer":
        raise HTTPException(status_code=404, detail="Transfer proposal job not found")
    payload = job.get("payload") or {}
    if isinstance(payload, str):
        payload = json.loads(payload)
    if payload.get("identity_hash") != identity_hash or str(payload.get("verified_wallet", "")).lower() != verified_wallet.lower():
        raise HTTPException(status_code=404, detail="Transfer proposal job not found")
    result = payload.get("result") or {}
    return {
        "status": job.get("status"),
        "tx_digest": result.get("tx_digest"),
        "error": "Transfer proposal could not be submitted" if job.get("status") == "failed" else None,
    }


class ReviewResolveRequest(BaseModel):
    action: str
    identity_hash: str | None = None
    creator_x_handle: str | None = None
    notes: str | None = None
    resolved_by: str | None = None


@router.get("/reviews")
async def list_reviews(
    network: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    net = _network_param(network)
    items = posts_repo.list_needs_review(net, limit=limit, offset=offset)
    return {"network": net, "items": items, "limit": limit, "offset": offset}


@router.get("/reviews/{post_id}")
async def get_review(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    post = posts_repo.get(net, post_id)
    if not post or post.get("analysis_status") != "needs_review":
        raise HTTPException(status_code=404, detail="Review item not found")
    from app.db.discovery_repository import ProvenanceHitRepository

    hits = []
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM provenance_hits
                WHERE network = %s AND post_id = %s
                ORDER BY created_at DESC LIMIT 10
                """,
                (net, post_id),
            )
            hits = [dict(r) for r in cur.fetchall()]
    return {"network": net, "post": post, "provenance_hits": hits}


@router.post("/reviews/{post_id}/resolve")
async def resolve_review(
    post_id: str,
    body: ReviewResolveRequest,
    network: str | None = Query(default=None),
):
    net = _network_param(network)
    post = posts_repo.get(net, post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    action = body.action.strip().lower()
    if action not in ("approve_escrow", "reject", "requeue"):
        raise HTTPException(status_code=400, detail="Invalid action")

    posts_repo.resolve_review(
        net,
        post_id,
        action=action,
        resolved_by=body.resolved_by,
        notes=body.notes,
    )

    if action == "approve_escrow":
        media_urls = post.get("media_urls") or []
        if isinstance(media_urls, str):
            media_urls = json.loads(media_urls)
        media_types = post.get("media_types") or []
        if isinstance(media_types, str):
            media_types = json.loads(media_types)
        media_url = media_urls[0] if media_urls else ""
        media_type = int(media_types[0]) if media_types else 1
        override = {}
        if body.identity_hash:
            override["identity_hash"] = body.identity_hash
        if body.creator_x_handle:
            override["creator_x_handle"] = body.creator_x_handle
            override.setdefault("identity_hash", identity_hash_from_x_handle(body.creator_x_handle))
        jobs_repo.enqueue(
            net,
            post_id=post_id,
            job_type="analyze_post",
            media_url=media_url,
            media_type=media_type,
            payload={"review_override": override} if override else {},
        )
    elif action == "requeue":
        media_urls = post.get("media_urls") or []
        if isinstance(media_urls, str):
            media_urls = json.loads(media_urls)
        media_types = post.get("media_types") or []
        if isinstance(media_types, str):
            media_types = json.loads(media_types)
        jobs_repo.enqueue(
            net,
            post_id=post_id,
            job_type="analyze_post",
            media_url=media_urls[0] if media_urls else "",
            media_type=int(media_types[0]) if media_types else 1,
        )

    return {"network": net, "post_id": post_id, "action": action, "status": "accepted"}


@router.get("/registry/username/{handle}")
async def registry_username_lookup(handle: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    ih = identity_hash_from_x_handle(handle)
    record = beneficiaries_repo.get(net, ih)
    profile = load_network_profile(net)
    from app.services.poc_chain_helpers import (
        fetch_username_beneficiary_fields,
        resolve_beneficiary_object_for_identity,
    )

    beneficiary_id = resolve_beneficiary_object_for_identity(profile, ih)
    fields = fetch_username_beneficiary_fields(profile, beneficiary_id) if beneficiary_id else {}
    return {
        "network": net,
        "handle": handle,
        "identity_hash": ih,
        "beneficiary": record,
        "beneficiary_id": beneficiary_id,
        "on_chain_fields": fields,
    }


@router.get("/assets/{asset_id}/derivatives")
async def get_asset_derivatives(asset_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    profile = load_network_profile(net)
    gql = fetch_media_asset(profile, asset_id)
    if gql and gql.get("derivativeGraph"):
        return {"network": net, "asset_id": asset_id, "derivative_graph": gql["derivativeGraph"], "source": "graphql"}
    edges = derivative_edges_repo.list_for_asset(net, asset_id)
    return {"network": net, "asset_id": asset_id, "edges": edges, "source": "local"}


@router.get("/assets/{asset_id}/resolved-policy")
async def get_resolved_policy(asset_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    profile = load_network_profile(net)
    gql = fetch_media_asset(profile, asset_id)
    policy = (gql or {}).get("resolvedPolicy")
    return {"network": net, "asset_id": asset_id, "resolved_policy": policy, "source": "graphql" if policy else "none"}


@router.get("/posts/{post_id}/playback-policy")
async def get_playback_policy(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    profile = load_network_profile(net)
    gql = fetch_post_playback_policy(profile, post_id)
    if gql:
        return {"network": net, "post_id": post_id, **gql, "source": "graphql"}
    snap = post_enforcement_repo.get(net, post_id)
    if snap:
        return {"network": net, "post_id": post_id, "snapshot": snap, "source": "local"}
    raise HTTPException(status_code=404, detail="Playback policy unavailable")


@router.get("/posts/{post_id}/bindings")
async def get_post_bindings(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    snap = post_enforcement_repo.get(net, post_id)
    profile = load_network_profile(net)
    gql = fetch_post_playback_policy(profile, post_id)
    return {
        "network": net,
        "post_id": post_id,
        "embedded_bindings": (gql or {}).get("embeddedBindings") or (snap or {}).get("bindings_json") or [],
        "usage_decisions": (gql or {}).get("usageDecisions") or (snap or {}).get("usage_decisions_json") or [],
    }


@router.post("/posts/{post_id}/refresh-decisions")
async def refresh_post_decisions(post_id: str, network: str | None = Query(default=None)):
    net = _network_param(network)
    snap = post_enforcement_repo.get(net, post_id) or {}
    binding_ids = [
        int(b.get("binding_id") or b.get("bindingId") or 0)
        for b in (snap.get("bindings_json") or [])
        if int(b.get("binding_id") or b.get("bindingId") or 0) > 0
    ]
    if not binding_ids:
        raise HTTPException(status_code=400, detail="No bindings to refresh")
    job_id = jobs_repo.enqueue(
        net,
        post_id,
        job_type="refresh_post_usage_decisions",
        payload={"post_id": post_id, "binding_ids": binding_ids},
    )
    return {"network": net, "post_id": post_id, "job_id": job_id, "status": "enqueued"}


class PtbDerivativeFinalizeRequest(BaseModel):
    content_commitment_hex: str
    media_type: int = 1
    parents: list[dict] = []


@router.post("/ptb/derivative-finalize")
async def ptb_derivative_finalize(body: PtbDerivativeFinalizeRequest):
    pending = PendingAssetInput(
        content_commitment=bytes.fromhex(body.content_commitment_hex),
        media_type=body.media_type,
    )
    parents = [
        ParentEdgeInput(
            parent_asset_id=str(p["parent_asset_id"]),
            license_instance_id=str(p["license_instance_id"]),
            template_version_id=str(p["template_version_id"]),
            relationship_type=int(p.get("relationship_type") or 1),
        )
        for p in body.parents
    ]
    recipe = build_derivative_finalize_ptb(pending, parents) if parents else build_original_finalize_ptb(pending)
    return {"recipe": recipe.to_dict()}


class MediaAssetRightsPrepareRequest(BaseModel):
    media_asset_id: str
    claims: list[dict]
    usage_grants: list[dict]
    target: dict | None = None
    network: str | None = None


def _resolve_rights_bundle(network: str, claims: list[dict], usage_grants: list[dict], target: dict | None):
    try:
        resolved = resolve_rights_target(network, claims, target)
        commitment = commitment_for_resolution(claims, usage_grants, resolved)
    except RightsResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return resolved, commitment


@router.get("/disputes/media-asset-rights/x-target")
async def media_asset_rights_x_target(
    handle: str = Query(..., description="X handle, with or without @"),
    network: str | None = Query(default=None),
):
    """Where a dispute naming an X account sends the rights: its vault, existing or not yet made."""
    net = _network_param(network)
    try:
        return {"network": net, **resolve_x_handle_target(net, handle)}
    except RightsResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/disputes/media-asset-rights/prepare")
async def prepare_media_asset_rights_dispute(body: MediaAssetRightsPrepareRequest):
    net = _network_param(body.network)
    resolved, commitment = _resolve_rights_bundle(net, body.claims, body.usage_grants, body.target)
    return {
        "network": net,
        "media_asset_id": body.media_asset_id,
        "claims_commitment": "0x" + commitment.hex(),
        "target": resolved,
        "submit_function": resolved["submit_function"],
    }


class MediaAssetRightsSubmitRequest(BaseModel):
    proposal_id: str
    media_asset_id: str
    submitter: str
    claims: list[dict]
    usage_grants: list[dict]
    target: dict | None = None
    network: str | None = None


@router.post("/disputes/media-asset-rights/submit")
async def submit_media_asset_rights_bundle(body: MediaAssetRightsSubmitRequest):
    net = _network_param(body.network)
    resolved, commitment = _resolve_rights_bundle(net, body.claims, body.usage_grants, body.target)
    claims_bcs, grants_bcs = split_claims_and_grants_bcs(body.claims, body.usage_grants)
    rights_bundles_repo.upsert(
        net,
        proposal_id=body.proposal_id,
        media_asset_id=body.media_asset_id,
        claims_commitment=commitment,
        claims_bcs=claims_bcs,
        usage_grants_bcs=grants_bcs,
        submitter=body.submitter,
        status="pending",
        target_kind=int(resolved["target_kind"]),
        beneficiary_address=str(resolved["beneficiary_address"]),
        target_vault_id=resolved.get("vault_id"),
        target_username=resolved.get("username"),
        identity_source=resolved.get("identity_source"),
        identity_hash=resolved.get("identity_hash"),
    )
    return {
        "network": net,
        "proposal_id": body.proposal_id,
        "claims_commitment": "0x" + commitment.hex(),
        "target": resolved,
        "submit_function": resolved["submit_function"],
        "status": "pending",
    }


@router.get("/disputes/media-asset-rights/{proposal_id}/bundle")
async def get_media_asset_rights_bundle(proposal_id: str):
    row = rights_bundles_repo.get(proposal_id)
    if not row:
        raise HTTPException(status_code=404, detail="Bundle not found")
    commitment = row["claims_commitment"]
    if isinstance(commitment, memoryview):
        commitment = commitment.tobytes()
    return {
        "proposal_id": row["proposal_id"],
        "media_asset_id": row["media_asset_id"],
        "submitter": row["submitter"],
        "status": row["status"],
        "claims_commitment": "0x" + bytes(commitment).hex(),
        "claims_bcs_hex": "0x" + bytes(row["claims_bcs"]).hex(),
        "usage_grants_bcs_hex": "0x" + bytes(row["usage_grants_bcs"]).hex(),
        "target_kind": row.get("target_kind"),
        "beneficiary_address": row.get("beneficiary_address"),
        "target_vault_id": row.get("target_vault_id"),
        "target_username": row.get("target_username"),
        "identity_source": row.get("identity_source"),
        "identity_hash": row.get("identity_hash"),
    }


@router.get("/health")
async def oracle_health(network: str | None = Query(default=None)):
    net = _network_param(network)
    profile = load_network_profile(net)
    stream_id = resolve_checkpoint_stream_id(profile)
    package_id = resolve_event_stream_id(profile)
    sync_mode = resolve_sync_mode(profile)
    client = init_myso_client()
    return {
        "network": net,
        "stream_id": stream_id,
        "package_id": package_id,
        "sync_mode": sync_mode,
        "sync": checkpoints_repo.get(net, stream_id) or {},
        "pending_jobs": jobs_repo.pending_count(net),
        "mysocial": mysocial_readiness_payload(client),
        "websocket_connections": 0,
        "mock_mode": profile.grpc_sync.mock_mode,
    }
