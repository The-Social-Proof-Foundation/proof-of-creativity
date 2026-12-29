"""Oracle worker — processes analyze and claim jobs."""

from __future__ import annotations

import asyncio
import os
import re
import time
from functools import partial

import structlog

from app.chain.rpc_client import TransactionSubmitter
from app.db.discovery_repository import ProvenanceHitRepository
from app.db.oracle_repository import (
    AttestationRepository,
    ChainPostRepository,
    CompositionAnalysisRepository,
    ConfigCacheRepository,
    DerivativeEdgeRepository,
    FingerprintObservationRepository,
    JobRepository,
    MediaAssetRepository,
    MediaAssetUsageRepository,
    MediaAssetRightsBundleRepository,
    PendingDerivativeAssetRepository,
    PostEnforcementSnapshotRepository,
)
from app.discovery.store import DiscoveryStore
from app.network_config import get_settings, load_network_profile
from app.services.analysis.media_fetcher import MediaNotReadyError
from app.services.analysis.pipeline import AnalysisService
from app.services.decision_engine import DecisionEngine, addresses_equal, post_owner, redirect_share_bps
from app.services.dripdrop_video_client import extract_asset_id_from_hls, get_dripdrop_video_client
from app.services.events import event_bus
from app.services.proof_bundle import ProofBundleService
from app.services.username_beneficiary import UsernameBeneficiaryService
from app.services.vault_lifecycle import VaultLifecycleService
from app.services.poc_submission import build_composition_submission
from app.services.composition_submission import (
    AssetVersionInput,
    USAGE_SOCIAL_POST,
    build_attach_and_analyze_calls,
)
from app.services.media_asset_submission import (
    ASSET_KIND_SOUND_RECORDING,
    ASSET_KIND_VISUAL_WORK,
    ORIGINALITY_DERIVATIVE,
    ORIGINALITY_ORIGINAL,
    MediaResolutionResult,
    PUBLIC_DOMAIN_OWNER,
    SEED_PUBLIC_DOMAIN_LICENSES,
    USAGE_MUSIC_SOUNDTRACK,
    USAGE_REMIX,
    build_finalize_media_asset_move_call,
    build_submit_media_resolution_move_call,
    audio_rights_from_intent,
    seed_anchor_commitments,
    seed_anchor_rights,
    usage_permitted,
    verified_visual_registration_rights,
)
from app.services.coverage import (
    clip_coverage,
    heard_seconds,
    post_clips,
    post_length_seconds,
    sound_coverage,
    weighted_share_bps,
)
from app.services.sound_credit import (
    credit_sounds,
    live_usage_grants,
    registered_songs,
    soundtrack_license_bps,
)
from app.services.source_access import fetch_audio_source
from app.services.standalone_audio_resolution import (
    fetch_and_analyze_standalone_audio,
)
from app.services.derivative_graph_submission import (
    ParentEdgeInput,
    PendingAssetInput,
    build_derivative_finalize_ptb,
    build_materialize_initial_resolved_policy_move_call,
    build_original_finalize_ptb,
)
from app.services.post_enforcement_submission import (
    MEDIA_COMPONENT_AUDIO,
    MEDIA_COMPONENT_AUDIO_NOT_DETECTED,
    MEDIA_COMPONENT_IMAGE,
    MEDIA_COMPONENT_VIDEO,
    EmbeddedAssetBinding,
    audio_edit_recipe_commitment,
    build_record_embedded_bindings_move_call,
    build_refresh_post_usage_decisions_ptb,
    build_submit_candidate_revenue_manifest_move_call,
    deterministic_binding_id,
)
from app.services.media_asset_rights_governance_submission import (
    build_finalize_media_asset_rights_governance_move_call,
    build_implement_media_asset_rights_move_call,
    build_implement_media_asset_rights_to_beneficiary_move_call,
    build_implement_media_asset_rights_to_offchain_identity_move_call,
    build_implement_media_asset_rights_to_onchain_username_move_call,
    build_implement_media_asset_rights_to_profile_username_move_call,
)
from app.chain.bcs_media_asset_claims import (
    decode_claims_vector_bcs,
    decode_usage_grants_vector_bcs,
)
from app.services.rights_resolution import (
    TARGET_KIND_OFFCHAIN,
    TARGET_KIND_ONCHAIN_USERNAME,
    TARGET_KIND_VAULT,
    TARGET_KIND_WALLET,
    commitment_for_resolution,
    target_from_bundle_row,
)
from app.services.indexer_graphql_client import (
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_STATUS_COMMUNITY_VOTING,
    PROPOSAL_STATUS_IMPLEMENTED,
    PROPOSAL_STATUS_REJECTED,
    SignatureCheckUnavailable,
    fetch_media_asset_usages,
    fetch_poc_governance_proposals,
    fetch_post_playback_policy,
    is_media_asset_rights_proposal,
    verify_personal_message,
)
from app.services.poc_utils import (
    DERIVATIVE_TARGET_WALLET,
    MEDIA_TYPE_AUDIO,
    MEDIA_TYPE_IMAGE,
    MEDIA_TYPE_VIDEO,
    similarity_float_to_u64_percent,
    truncate_evidence_urls,
    truncate_reasoning,
)

logger = structlog.get_logger()

SEED_MEDIA_TYPES = {"image": MEDIA_TYPE_IMAGE, "video": MEDIA_TYPE_VIDEO, "audio": MEDIA_TYPE_AUDIO}

POC_GOV_POLL_INTERVAL_SECS = int(os.getenv("POC_GOVERNANCE_POLL_INTERVAL_SECS", "30"))
POC_GOV_IMPLEMENT_ENABLED = os.getenv("POC_GOVERNANCE_IMPLEMENT_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)
POC_POST_REFRESH_AFTER_RIGHTS = os.getenv(
    "POC_POST_REFRESH_AFTER_RIGHTS_IMPLEMENT", "true"
).lower() in ("1", "true", "yes")


# post::MAX_MEDIA_URLS also caps how many media assets one post can list.
MAX_POST_ASSETS = 10

# proof_of_creativity::EDisputeInProgress — composition is frozen while a staked dispute votes.
_DISPUTE_IN_PROGRESS_ABORT = re.compile(
    r'Identifier\("proof_of_creativity"\).*?\},\s*34\)', re.S
)


class CompositionDeferredForDispute(Exception):
    """Re-run once the post's PoCDisputeResolvedEvent arrives (grpc_sync releases the job)."""

    def __init__(self, post_id: str, payload: dict) -> None:
        super().__init__(f"composition for {post_id} deferred until its PoC dispute resolves")
        self.post_id = post_id
        self.payload = payload


class RequeueJob(Exception):
    """Return the job to pending with an updated payload (e.g. clips still waiting to register)."""

    def __init__(self, reason: str, payload: dict, delay_seconds: int = 60) -> None:
        super().__init__(reason)
        self.payload = payload
        self.delay_seconds = delay_seconds


def _tx_failure(tx: dict) -> str | None:
    """On-chain aborts come back from execute as success=True with effects status 'failure'."""
    status = tx.get("status") or {}
    if isinstance(status, dict) and status.get("status") == "failure":
        return str(status.get("error") or "transaction failed")
    return None


def _is_dispute_in_progress_abort(error: str) -> bool:
    return bool(_DISPUTE_IN_PROGRESS_ABORT.search(error or ""))


def _move_option_id(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, list):
        return str(value[0]) if value else None
    if isinstance(value, dict):
        for key in ("vec", "Some", "id"):
            if key in value:
                return _move_option_id(value[key])
        if isinstance(value.get("fields"), dict):
            return _move_option_id(value["fields"])
    return None


def _first_address(values) -> str | None:
    for v in values or []:
        if v:
            return str(v)
    return None


def _sections_text(sections: list) -> str:
    return ", ".join(f"{start:.1f}-{end:.1f}s" for start, end in sections)


def _is_media_not_ready(exc: BaseException) -> bool:
    if isinstance(exc, MediaNotReadyError):
        return True
    # httpx errors that bubble from nested callers without MediaNotReadyError wrap
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in {404, 408, 425, 429, 503}


class OracleWorker:
    def __init__(self, network: str) -> None:
        self.network = network
        self.settings = get_settings()
        self.profile = load_network_profile(network)
        self.jobs = JobRepository()
        self.posts = ChainPostRepository()
        self.attestations = AttestationRepository()
        self.config_cache = ConfigCacheRepository()
        self.analysis = AnalysisService()
        self.decisions = DecisionEngine()
        self.proofs = ProofBundleService(network)
        self.beneficiaries = UsernameBeneficiaryService(network)
        self.vault_lifecycle = VaultLifecycleService(network)
        self.submitter = TransactionSubmitter(network)
        self.media_assets = MediaAssetRepository()
        self.fingerprint_obs = FingerprintObservationRepository()
        self.provenance = ProvenanceHitRepository()
        self.discovery = DiscoveryStore()
        self.asset_usages = MediaAssetUsageRepository()
        self.composition_records = CompositionAnalysisRepository()
        self.pending_assets = PendingDerivativeAssetRepository()
        self.derivative_edges = DerivativeEdgeRepository()
        self.post_enforcement = PostEnforcementSnapshotRepository()
        self.rights_bundles = MediaAssetRightsBundleRepository()

    async def run_forever(self) -> None:
        logger.info("Oracle worker started", network=self.network)
        sem = asyncio.Semaphore(self.settings.oracle_worker_concurrency)
        # HLS playback URLs used to be downloaded as bare playlists, which failed with this
        # error; media_fetcher now remuxes them, so give those jobs another run.
        released = self.jobs.release_interrupted(self.network)
        if released:
            logger.warning("Requeued oracle jobs interrupted by a restart", network=self.network, count=released)
        requeued = self.jobs.requeue_failed_matching(self.network, "No video stream found in file")
        if requeued:
            logger.warning("Requeued jobs that failed on HLS playlists", network=self.network, count=requeued)
        if POC_GOV_IMPLEMENT_ENABLED:
            asyncio.create_task(self._poll_media_asset_rights_governance())
        while True:
            job = self.jobs.claim_next(self.network)
            if not job:
                await asyncio.sleep(1.0)
                continue
            asyncio.create_task(self._run_job(job, sem))

    async def _run_job(self, job: dict, sem: asyncio.Semaphore) -> None:
        async with sem:
            job_id = str(job["id"])
            job_type = job.get("job_type") or "analyze_post"
            attempts = int(job.get("attempts") or 1)
            max_retries = int(getattr(self.settings, "oracle_max_retries", 5) or 5)
            job_result = None
            try:
                if job_type == "claim_beneficiary":
                    job_result = await self._process_claim(job)
                elif job_type == "propose_beneficiary_transfer":
                    job_result = await self._process_beneficiary_transfer_proposal(job)
                elif job_type == "resolve_media_asset":
                    await self._process_resolve_media_asset(job)
                elif job_type == "resolve_post_media":
                    await self._process_resolve_post_media(job)
                elif job_type == "finalize_derivative":
                    await self._process_finalize_derivative(job)
                elif job_type == "finalize_original":
                    await self._process_finalize_original(job)
                elif job_type == "materialize_policy":
                    await self._process_materialize_policy(job)
                elif job_type == "refresh_post_usage_decisions":
                    await self._process_refresh_post_usage_decisions(job)
                elif job_type == "anchor_seed_asset":
                    job_result = await self._process_anchor_seed_asset(job)
                elif job_type == "analyze_composition":
                    await self._process_analyze_composition(job)
                elif job_type == "poc_gov_finalize_rights":
                    await self._process_poc_gov_finalize_rights(job)
                elif job_type == "poc_gov_implement_rights":
                    await self._process_poc_gov_implement_rights(job)
                else:
                    await self._process_analyze(job)
                self.jobs.complete(job_id, "completed", result=job_result)
            except CompositionDeferredForDispute as exc:
                logger.info("Composition deferred for open PoC dispute", job_id=job_id, post_id=exc.post_id)
                self.jobs.defer_for_dispute(job_id, payload=exc.payload)
                return
            except RequeueJob as exc:
                if attempts < max_retries:
                    logger.info("Requeueing job", job_id=job_id, reason=str(exc), attempts=attempts)
                    self.jobs.requeue(
                        job_id,
                        error=str(exc),
                        delay_seconds=exc.delay_seconds,
                        payload=exc.payload,
                    )
                else:
                    self.jobs.complete(job_id, "failed", str(exc))
                    await self._report_audio_failure(job, exc)
                return
            except Exception as exc:
                if job_type not in {"claim_beneficiary", "resolve_media_asset", "resolve_post_media"} and _is_media_not_ready(exc) and attempts < max_retries:
                    # Exponential backoff: 15s, 30s, 60s, … capped at 120s
                    delay = min(120, 15 * (2 ** max(0, attempts - 1)))
                    logger.warning(
                        "Oracle media not ready; requeueing",
                        job_id=job_id,
                        post_id=job.get("post_id"),
                        attempts=attempts,
                        max_retries=max_retries,
                        delay_seconds=delay,
                        error=str(exc),
                    )
                    self.jobs.requeue(job_id, error=str(exc), delay_seconds=delay)
                    post_id = job.get("post_id")
                    if post_id:
                        self.posts.update_status(
                            self.network,
                            post_id,
                            analysis_status="pending_media",
                        )
                    return

                logger.exception("Oracle job failed", job_id=job_id, error=str(exc))
                self.jobs.complete(job_id, "failed", str(exc))
                await self._report_audio_failure(job, exc)
                await event_bus.publish(
                    "post.attestation.failed",
                    {
                        "network": self.network,
                        "post_id": job.get("post_id"),
                        "error": str(exc),
                    },
                )

    async def _report_audio_failure(self, job: dict, exc: Exception) -> None:
        if job.get("job_type") != "resolve_media_asset":
            return
        try:
            payload = job.get("payload") or {}
            if isinstance(payload, str):
                import json

                payload = json.loads(payload)
            request_id = str(payload.get("request_id") or job.get("post_id") or "")
            client = get_dripdrop_video_client()
            if int(payload.get("media_type") or 1) != 3 or not request_id or not client.enabled:
                return
            await client.audio_resolution_failed(
                resolution_request_id=request_id,
                reason=str(exc),
                retryable=not isinstance(exc, ValueError) or "expired" in str(exc),
            )
        except Exception as report_exc:
            logger.warning("audio failure report failed", job_id=str(job.get("id")), error=str(report_exc))

    async def _resolve_legacy_analyze_job(self, job: dict) -> bool:
        """Old analyze jobs call a removed entry. Register the clip when the post has commitments."""
        from app.chain.event_parser import parse_post_media_clips

        post_id = str(job.get("post_id") or "")
        media_url = str(job.get("media_url") or "")
        if not post_id or not self.submitter.client:
            return False
        fields, err = self.submitter.client.fetch_post_fields(post_id)
        if err or not fields:
            return False
        metadata = fields.get("metadata_json")
        if isinstance(metadata, dict):
            metadata = metadata.get("Some") or metadata.get("fields")
        clips = parse_post_media_clips(
            [media_url] if media_url else [],
            [int(job.get("media_type") or 1)],
            metadata if isinstance(metadata, str) else None,
        )
        if not clips:
            return False
        owner = fields.get("owner")
        if isinstance(owner, dict):
            owner = owner.get("id") or owner.get("bytes")
        await self._process_resolve_post_media(
            {
                "post_id": post_id,
                "payload": {
                    "post_id": post_id,
                    "clips": clips,
                    "existing_media_asset_ids": [],
                    "submitter": str(owner or ""),
                    "media_urls": [media_url] if media_url else [],
                    "spt_id": fields.get("spt_id"),
                },
            }
        )
        return True

    async def _process_analyze(self, job: dict) -> None:
        if await self._resolve_legacy_analyze_job(job):
            return
        post_id = job["post_id"]
        media_url = job.get("media_url") or ""
        media_index = int(job.get("media_index") or 0)
        media_type = int(job.get("media_type") or 1)

        await event_bus.publish(
            "post.analysis.started",
            {"network": self.network, "post_id": post_id, "job_id": str(job["id"])},
        )
        self.posts.update_status(self.network, post_id, analysis_status="analyzing")

        post = self.posts.get(self.network, post_id) or {"post_id": post_id}
        metadata = post.get("metadata") or {}
        if isinstance(metadata, str):
            import json

            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}
        post_tx_digest = (
            post.get("tx_digest")
            or metadata.get("tx_digest")
            or metadata.get("transaction_digest")
            or ""
        )
        event_idx = int(metadata.get("event_sequence") or metadata.get("event_idx") or 0)
        event_sequence = event_idx * 1000 + media_index
        creator = post.get("creator_address") or ""

        analysis = await self.analysis.analyze(
            self.network,
            post_id,
            media_url,
            media_index,
            media_type,
            creator_wallet_address=creator or None,
            transaction_digest=str(post_tx_digest) or None,
            event_sequence=event_sequence,
            platform_id=post.get("platform_id") or metadata.get("platform_id"),
        )
        submission = self.decisions.build_submission(post, analysis)

        if submission.needs_review:
            self.posts.update_status(self.network, post_id, analysis_status="needs_review")
            return

        original_creator = submission.original_creator
        vault_provisioned = False
        if submission.off_network and submission.identity_hash and submission.original_creator is None:
            if submission.derivative_redirection_target == 1:
                original_creator, vault_provisioned = await self.vault_lifecycle.ensure_off_network_vault(
                    post_id=post_id,
                    identity_hash=submission.identity_hash,
                    username=analysis.matched_x_handle,
                    discovery_asset_id=analysis.discovery_asset_id,
                )
                if vault_provisioned and analysis.discovery_asset_id:
                    ProvenanceHitRepository().record(
                        network=self.network,
                        post_id=post_id,
                        query_media_id=analysis.media_id,
                        discovery_asset_id=analysis.discovery_asset_id,
                        creator_candidate_id=None,
                        similarity_score=analysis.highest_similarity_u64 / 100.0,
                        match_type="discovered",
                        work_confidence=analysis.work_confidence,
                        creator_confidence=analysis.creator_confidence,
                        decision="redirect_escrow",
                        vault_provisioned=True,
                        vault_identity_hash=submission.identity_hash,
                    )
                    DiscoveryStore().transition_asset(analysis.discovery_asset_id, "match_detected")
                    await self.vault_lifecycle.mark_claimable(
                        submission.identity_hash,
                        analysis.discovery_asset_id,
                    )

        cfg = self.submitter.get_poc_config()
        self.config_cache.set(self.network, cfg)
        reasoning = truncate_reasoning(
            submission.reasoning,
            int(cfg.get("max_reasoning_length") or 5000),
        )
        evidence = truncate_evidence_urls(submission.evidence_urls, int(cfg.get("max_evidence_urls") or 10))

        bundle = self.proofs.build_bundle(post, analysis, submission)
        proof_uri = self.proofs.store(bundle)
        if evidence is None:
            evidence = [proof_uri]
        else:
            evidence = list(evidence) + [proof_uri]

        tx = self.submitter.submit_analysis(
            post_id=post_id,
            media_type=submission.media_type,
            highest_similarity_score=submission.highest_similarity_score,
            original_creator=original_creator,
            derivative_redirection_target=submission.derivative_redirection_target,
            embedded_audio_only_derivative=submission.embedded_audio_only_derivative,
            apply_explicit_outcome=submission.apply_explicit_outcome,
            explicit_poc_outcome=submission.explicit_poc_outcome,
            reasoning=reasoning,
            evidence_urls=evidence,
        )
        tx_digest = tx.get("tx_hash")
        await event_bus.publish(
            "post.attestation.submitted",
            {"network": self.network, "post_id": post_id, "tx_digest": tx_digest},
        )

        self.attestations.insert(
            {
                "network": self.network,
                "post_id": post_id,
                "tx_digest": tx_digest,
                "media_type": submission.media_type,
                "highest_similarity_score": submission.highest_similarity_score,
                "original_creator": original_creator,
                "derivative_redirection_target": submission.derivative_redirection_target,
                "reasoning": reasoning,
                "evidence_urls": evidence,
                "status": "submitted",
            }
        )
        if tx_digest and not tx.get("mock"):
            self.attestations.mark_confirmed(self.network, str(tx_digest))
        self.posts.update_status(
            self.network,
            post_id,
            analysis_status="attested",
            highest_similarity_score=submission.highest_similarity_score,
            proof_bundle_uri=proof_uri,
            tx_digest=tx_digest,
        )
        await event_bus.publish(
            "post.attestation.confirmed",
            {
                "network": self.network,
                "post_id": post_id,
                "tx_digest": tx_digest,
                "poc_outcome": None,
            },
        )

        # Notify dripdrop-backend to start private-source retention (HLS posts only).
        try:
            dd = get_dripdrop_video_client()
            asset_id = extract_asset_id_from_hls(media_url, dd.media_host)
            if asset_id and dd.enabled and creator and post_tx_digest:
                await dd.analysis_complete(
                    asset_id=asset_id,
                    post_object_id=post_id,
                    creator_wallet_address=creator,
                    hls_url=media_url,
                    transaction_digest=str(post_tx_digest),
                    event_sequence=event_sequence,
                    status="succeeded",
                )
        except Exception as exc:
            logger.warning(
                "analysis-complete notify failed",
                post_id=post_id,
                error=str(exc),
            )

    async def _process_resolve_post_media(self, job: dict) -> None:
        """Post-first path: register each clip, then attach + analyze in one transaction."""
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)

        post_id = str(payload.get("post_id") or job.get("post_id") or "")
        submitter = str(payload.get("submitter") or "")
        clips = payload.get("clips")
        if not isinstance(clips, list) or not clips:
            fp_hex = str(payload.get("observed_fingerprint_commitment") or "")
            content_hex = str(payload.get("content_commitment") or "")
            if fp_hex and content_hex:
                clips = [
                    {
                        "content_commitment": content_hex,
                        "observed_fingerprint_commitment": fp_hex,
                        "media_type": int(payload.get("media_type") or 2),
                    }
                ]
            else:
                clips = []

        if not post_id or not clips:
            raise ValueError("resolve_post_media requires post_id and fingerprint/content commitments")

        resolved_ids: list[str] = []
        unresolved = 0
        from app.chain.ptb_builder import extract_created_object_id, extract_event_field

        for clip in clips:
            if not isinstance(clip, dict):
                continue
            existing_clip = str(clip.get("media_asset_id") or "")
            if existing_clip:
                if existing_clip not in resolved_ids:
                    resolved_ids.append(existing_clip)
                continue
            content_hex = str(clip.get("content_commitment") or payload.get("content_commitment") or "")
            fp_hex = str(
                clip.get("observed_fingerprint_commitment")
                or payload.get("observed_fingerprint_commitment")
                or ""
            )
            media_type = int(clip.get("media_type") or payload.get("media_type") or 2)
            if not fp_hex or not content_hex:
                raise ValueError("resolve_post_media requires post_id and fingerprint/content commitments")

            clip_payload = dict(payload)
            clip_payload.update(clip)
            try:
                request_id = str(clip.get("request_id") or "")
                if not request_id:
                    submit_mc = build_submit_media_resolution_move_call(
                        content_commitment=bytes.fromhex(content_hex),
                        observed_fingerprint_commitment=bytes.fromhex(fp_hex),
                        media_type=media_type,
                    )
                    submit_tx = self.submitter.submit_move_call(submit_mc)
                    request_id = extract_event_field(submit_tx, "MediaResolutionRequestedEvent", "request_id")
                    if not request_id:
                        request_id = extract_created_object_id(submit_tx)
                    if not request_id:
                        raise ValueError(
                            "resolve_post_media: could not parse MediaResolutionRequestedEvent.request_id"
                        )
                    # A retry must reuse the request rather than open a second one.
                    clip["request_id"] = request_id
                resolved_asset_id = await self._finalize_media_resolution(
                    request_id=request_id,
                    fp_hex=fp_hex,
                    content_hex=content_hex,
                    media_type=media_type,
                    submitter=submitter,
                    payload=clip_payload,
                )
            except Exception as exc:
                if not _is_media_not_ready(exc):
                    raise
                unresolved += 1
                logger.info("Clip not ready to register; composing without it", post_id=post_id, error=str(exc))
                continue
            if not resolved_asset_id:
                raise ValueError(f"resolve_post_media: finalize produced no asset id for post {post_id}")
            # Recorded so a deferred or requeued run skips registration for this clip.
            clip["media_asset_id"] = str(resolved_asset_id)
            if resolved_asset_id not in resolved_ids:
                resolved_ids.append(str(resolved_asset_id))

        payload["clips"] = clips
        if resolved_ids or payload.get("existing_media_asset_ids"):
            await self._compose_post(
                post_id=post_id,
                payload=payload,
                attach_ids=resolved_ids,
                unresolved_count=unresolved,
            )
        if unresolved:
            # The late clip goes through the same attach + analyze transaction on the next run.
            raise RequeueJob(f"{unresolved} clip(s) still waiting on registration", payload, delay_seconds=60)

    async def _finalize_media_resolution(
        self,
        *,
        request_id: str,
        fp_hex: str,
        content_hex: str,
        media_type: int,
        submitter: str,
        payload: dict,
    ) -> str:
        """Run finalize_media_asset for a resolution request; return canonical MediaAsset.id."""
        # A seed anchor is the registered stand-in for a seeded work: see _register_seed_anchor.
        anchor = payload.get("_seed_anchor")
        existing_asset_id = None
        if not anchor:
            existing_asset_id = self.fingerprint_obs.find_asset_for_fingerprint(self.network, fp_hex)
            if not existing_asset_id:
                existing = self.media_assets.find_by_fingerprint(self.network, fp_hex)
                existing_asset_id = str(existing["asset_id"]) if existing else None

        link_existing = existing_asset_id
        originality = ORIGINALITY_DERIVATIVE if link_existing else ORIGINALITY_ORIGINAL
        lineage = link_existing if link_existing else None
        corpus_media_id: str | None = anchor["corpus_media_id"] if anchor else None
        listened: dict = {"seed_anchor": anchor["discovery_asset_id"]} if anchor else {}

        if not link_existing and not anchor:
            # Near-duplicates (re-encode, crop, screen recording) become derivatives of the
            # earliest registered match; the original's owner can dispute afterwards.
            similar_parent, corpus_media_id, listened = await self._match_registered_asset(
                media_type=media_type,
                submitter=submitter,
                payload=payload,
            )
            if similar_parent:
                originality = ORIGINALITY_DERIVATIVE
                lineage = similar_parent

        if link_existing:
            existing_rights = self.media_assets.get(self.network, str(link_existing)) or {}
            rights_payload = existing_rights.get("rights_json") or {}
            if not rights_payload.get("claims") or not rights_payload.get("usage_grants"):
                raise ValueError("dedup target has no verified rights snapshot")
        elif anchor:
            rights_payload = anchor["rights"]
        elif media_type == 3:
            rights_payload = audio_rights_from_intent(
                intent=dict(payload.get("rights_intent") or {}),
                wallet_signature=str(payload.get("wallet_signature") or ""),
                submitter=submitter,
                content_commitment_hex=content_hex,
                verify_on_chain=partial(verify_personal_message, self.profile),
            )
        else:
            selected = payload.get("usage_rights")
            rights_payload = verified_visual_registration_rights(
                submitter=submitter,
                content_commitment_hex=content_hex,
                fingerprint_commitment_hex=fp_hex,
                parent_grants=self._copied_work_grants(lineage, submitter),
                selected_usages=[int(u) for u in selected] if isinstance(selected, list) else None,
            )

        resolution = MediaResolutionResult(
            request_id=request_id,
            content_commitment=bytes.fromhex(content_hex) if content_hex else b"",
            observed_fingerprint_commitment=bytes.fromhex(fp_hex) if fp_hex else b"",
            media_type=media_type,
            submitter=submitter,
            link_to_existing_id=link_existing,
            originality_status=originality,
            lineage_parent_id=lineage,
            asset_kind=(ASSET_KIND_SOUND_RECORDING if media_type == 3 else ASSET_KIND_VISUAL_WORK),
            claims=list(rights_payload.get("claims") or []),
            usage_grants=list(rights_payload.get("usage_grants") or []),
            dedup_matched=bool(link_existing),
        )
        move_call = build_finalize_media_asset_move_call(resolution)
        tx = self.submitter.submit_finalize_media_asset(move_call)
        failure = _tx_failure(tx)
        if failure:
            raise RuntimeError(f"finalize_media_asset failed: {failure}")
        tx_digest = tx.get("tx_hash")

        from app.chain.ptb_builder import extract_created_object_id, extract_media_asset_resolved_id

        resolved_asset_id = extract_media_asset_resolved_id(tx)
        if not resolved_asset_id:
            resolved_asset_id = extract_created_object_id(tx)
        if not resolved_asset_id:
            resolved_asset_id = link_existing or request_id

        if link_existing:
            self.fingerprint_obs.record(
                self.network,
                {
                    "fingerprint_commitment": fp_hex,
                    "content_commitment": content_hex,
                    "media_asset_id": resolved_asset_id,
                    "request_id": request_id,
                    "media_type": media_type,
                    "submitter": submitter,
                },
            )
            await event_bus.publish(
                "media_asset.resolved",
                {
                    "network": self.network,
                    "request_id": request_id,
                    "asset_id": resolved_asset_id,
                    "linked_existing": True,
                    "tx_digest": tx_digest,
                },
            )
            return str(resolved_asset_id)

        # The new shared asset is not readable on the fullnode for a moment after creation.
        materialize = build_materialize_initial_resolved_policy_move_call(str(resolved_asset_id))
        last_error: Exception | None = None
        for _ in range(5):
            await asyncio.sleep(1)
            try:
                self.submitter.submit_move_call(materialize)
                last_error = None
                break
            except RuntimeError as exc:
                if "unable to fetch object" not in str(exc):
                    raise
                last_error = exc
        if last_error:
            raise last_error
        claim_creators = [
            c["claimant"]
            for c in rights_payload.get("claims", [])
            if int(c.get("claim_type", 0)) == 1
        ]
        rights_controllers = [
            c["claimant"]
            for c in rights_payload.get("claims", [])
            if int(c.get("claim_type", 0)) in (2, 3)
        ]
        self.fingerprint_obs.record(
            self.network,
            {
                "fingerprint_commitment": fp_hex,
                "content_commitment": content_hex,
                "media_asset_id": resolved_asset_id,
                "request_id": request_id,
                "media_type": media_type,
                "submitter": submitter,
            },
        )
        self.media_assets.upsert(
            self.network,
            {
                "asset_id": resolved_asset_id,
                "content_commitment": content_hex,
                "fingerprint_commitment": fp_hex,
                "media_type": media_type,
                "originality_status": originality,
                "lineage_parent_id": lineage,
                "creators": claim_creators or ([submitter] if submitter else []),
                "rights_controllers": rights_controllers,
                "rights_json": rights_payload,
                "linked_existing": bool(link_existing),
                "resolve_tx_digest": tx_digest,
                "request_id": request_id,
                "corpus_media_id": corpus_media_id,
                "metadata": listened,
            },
        )
        await event_bus.publish(
            "media_asset.resolved",
            {
                "network": self.network,
                "request_id": request_id,
                "asset_id": resolved_asset_id,
                "linked_existing": bool(link_existing),
                "tx_digest": tx_digest,
            },
        )
        return str(resolved_asset_id)

    def _poc_thresholds(self) -> tuple[int, int, int]:
        cfg = None
        try:
            cfg = self.config_cache.get(self.network)
        except Exception:
            cfg = None
        if not cfg:
            cfg = self.submitter.get_poc_config()
        return (
            int(cfg.get("image_threshold") or 95),
            int(cfg.get("video_threshold") or 95),
            int(cfg.get("audio_threshold") or 95),
        )

    def _copied_work_grants(self, parent_id: str | None, submitter: str) -> list[dict] | None:
        """Live grants of someone else's work being copied; None for original or the poster's own work."""
        if not parent_id:
            return None
        parent = self._load_composition_asset(parent_id)
        if any(addresses_equal(c, submitter) for c in parent["creators"]):
            return None
        return [] if parent["usage_paused"] else parent["usage_grants"]

    def _parent_post_asset_ids(self, parent_post_id: str | None) -> set[str]:
        if not parent_post_id:
            return set()
        if self.submitter.client:
            fields, err = self.submitter.client.fetch_post_fields(parent_post_id)
            if fields and not err and isinstance(fields.get("media_asset_ids"), list):
                return {str(a) for a in fields["media_asset_ids"] if a}
        row = self.posts.get(self.network, parent_post_id) or {}
        return {str(a) for a in (row.get("media_asset_ids") or []) if a}

    async def _match_registered_asset(
        self,
        *,
        media_type: int,
        submitter: str,
        payload: dict,
    ) -> tuple[str | None, str | None, list[dict]]:
        """Similarity search at registration → (lineage parent asset, corpus media_id, what was heard).

        A match only counts when it maps to a registered MediaAsset (off-network corpus can't
        be a lineage parent) and scores at or above the on-chain threshold for its media type.
        Assets on a quote repost's parent post win, then the earliest registered. A song's parent is
        always another song: a video that used it first doesn't own it.
        """
        precomputed = payload.get("_registration_similarity")
        if isinstance(precomputed, dict):
            corpus_media_id = precomputed.get("media_id")
            candidates = [(str(m), int(score)) for m, score in precomputed.get("matches") or []]
            heard = []
            duration_s = precomputed.get("duration_s")
        else:
            media_url = str(payload.get("url") or "")
            if not media_url:
                urls = payload.get("media_urls") or []
                media_url = str(urls[0]) if urls else ""
            if not media_url:
                return None, None, []
            result = await self.analysis.analyze(
                self.network,
                str(payload.get("post_id") or ""),
                media_url,
                int(payload.get("index") or 0),
                media_type,
                creator_wallet_address=submitter or None,
                platform_id=payload.get("platform_id"),
            )
            corpus_media_id = result.media_id
            duration_s = result.duration_s
            candidates = [
                (m.media_id, similarity_float_to_u64_percent(m.similarity_score)) for m in result.matches
            ]
            heard = result.sounds

        image_thr, video_thr, audio_thr = self._poc_thresholds()
        if media_type == MEDIA_TYPE_AUDIO:
            threshold = audio_thr
        elif media_type == 2:
            threshold = video_thr
        else:
            threshold = image_thr

        own_corpus = str(corpus_media_id) if corpus_media_id else ""
        parent_assets = self._parent_post_asset_ids(payload.get("parent_post_id"))
        best_key = None
        best_asset: str | None = None
        unregistered: list[tuple[str, int]] = []
        for media_id, score in candidates:
            if score < threshold:
                continue
            # This upload's own corpus row is not a parent. An earlier asset from the
            # same wallet still is: posting the same picture again is a copy.
            if own_corpus and media_id == own_corpus:
                continue
            row = self.media_assets.find_by_corpus_media_id(self.network, media_id)
            if not row:
                unregistered.append((media_id, score))
                continue
            if media_type == MEDIA_TYPE_AUDIO and int(row.get("media_type") or 0) != MEDIA_TYPE_AUDIO:
                continue
            asset_id = str(row["asset_id"])
            key = (0 if asset_id in parent_assets else 1, str(row.get("registered_at") or ""))
            if best_key is None or key < best_key:
                best_key = key
                best_asset = asset_id
        if best_asset is None and unregistered:
            # A seeded work is not a MediaAsset yet. Registering it first keeps the uploader from
            # being recorded as the original author of someone else's work.
            best_asset = await self._seed_anchor_for(unregistered, media_type)

        def find_asset(media_id: str) -> dict | None:
            return self.media_assets.find_by_corpus_media_id(self.network, media_id)

        sounds = credit_sounds(
            heard,
            find_asset=find_asset,
            threshold=audio_thr,
            submitter=submitter,
            excluded_ids=[best_asset] if best_asset else [],
        )
        # `heard_songs` is present only when a video was listened to.
        listened: dict = (
            {"sounds": sounds, "heard_songs": registered_songs(heard, find_asset=find_asset)}
            if media_type == MEDIA_TYPE_VIDEO
            else {}
        )
        if duration_s:
            listened["duration_s"] = float(duration_s)
        return best_asset, (str(corpus_media_id) if corpus_media_id else None), listened

    async def _seed_anchor_for(self, matches: list[tuple[str, int]], media_type: int) -> str | None:
        """The seed anchor for the best-scoring seeded work among `matches`, registered if needed."""
        store = self.discovery
        for media_id, _score in sorted(matches, key=lambda m: m[1], reverse=True):
            found = self.provenance.get_embedding_provenance(media_id) or {}
            discovery_asset_id = found.get("discovery_asset_id")
            if found.get("corpus_scope") != "discovered" or not discovery_asset_id:
                continue
            source = store.match_rights(str(discovery_asset_id))
            if not source or not source.get("seed"):
                continue
            seed_type = SEED_MEDIA_TYPES.get(str(source.get("media_type")))
            # A song's parent is always another song; pictures and videos anchor each other.
            if seed_type is None or (media_type == MEDIA_TYPE_AUDIO) != (seed_type == MEDIA_TYPE_AUDIO):
                continue
            # Video matches name a frame; the anchor is keyed by the seed's own corpus row.
            corpus_id = str(source.get("corpus_media_id") or media_id)
            return await self._register_seed_anchor(source, corpus_id, seed_type)
        return None

    async def _process_anchor_seed_asset(self, job: dict) -> dict:
        """Register a reusable seed work as its anchor MediaAsset (queued by the discovery scheduler)."""
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        discovery_asset_id = str(payload.get("discovery_asset_id") or "")
        source = self.discovery.match_rights(discovery_asset_id)
        if not source or source.get("rights_class") != "open" or not source.get("corpus_media_id"):
            raise ValueError(f"seed asset {discovery_asset_id} is not a fingerprinted open-license work")
        seed_type = SEED_MEDIA_TYPES.get(str(source.get("media_type")))
        if seed_type is None:
            raise ValueError(f"seed asset {discovery_asset_id} has unsupported media type")
        asset_id = await self._register_seed_anchor(source, str(source["corpus_media_id"]), seed_type)
        return {"asset_id": asset_id}

    async def _register_seed_anchor(self, source: dict, corpus_media_id: str, media_type: int) -> str:
        """Register a seeded work as its own MediaAsset, credited to its creator's vault or, for
        public-domain works and unapproved creators, to PUBLIC_DOMAIN_OWNER. Uploads that match
        it become derivatives."""
        existing = self.media_assets.find_by_corpus_media_id(self.network, corpus_media_id)
        if existing:
            return str(existing["asset_id"])
        claimant = await self._seed_claimant(source)
        meta = source.get("canonical_metadata") or {}
        if isinstance(meta, str):
            import json

            meta = json.loads(meta)
        rights = seed_anchor_rights(
            claimant=claimant,
            license_code=source.get("license"),
            evidence={
                "source_url": source.get("external_source_url"),
                "source_page_url": meta.get("source_page_url"),
                "license": source.get("license"),
                "license_url": meta.get("license_url"),
                "creator_name": meta.get("creator_name"),
            },
        )
        content, fingerprint = seed_anchor_commitments(str(source["external_source_url"]), corpus_media_id)
        from app.chain.ptb_builder import extract_created_object_id, extract_event_field

        submit_tx = self.submitter.submit_move_call(
            build_submit_media_resolution_move_call(
                content_commitment=content,
                observed_fingerprint_commitment=fingerprint,
                media_type=media_type,
            )
        )
        request_id = extract_event_field(submit_tx, "MediaResolutionRequestedEvent", "request_id")
        request_id = request_id or extract_created_object_id(submit_tx)
        if not request_id:
            raise ValueError("seed anchor: could not parse MediaResolutionRequestedEvent.request_id")
        asset_id = await self._finalize_media_resolution(
            request_id=str(request_id),
            fp_hex=fingerprint.hex(),
            content_hex=content.hex(),
            media_type=media_type,
            submitter=claimant,
            payload={
                "_seed_anchor": {
                    "rights": rights,
                    "corpus_media_id": corpus_media_id,
                    "discovery_asset_id": str(source["discovery_asset_id"]),
                }
            },
        )
        # The public catalog syncs by updated_at: this makes the work show up there now.
        self.discovery.touch_asset(str(source["discovery_asset_id"]))
        logger.info(
            "Seed work registered as anchor asset",
            discovery_asset_id=source["discovery_asset_id"],
            asset_id=asset_id,
            claimant=claimant,
        )
        return asset_id

    async def _seed_claimant(self, source: dict) -> str:
        if str(source.get("license") or "").strip().lower() in SEED_PUBLIC_DOMAIN_LICENSES:
            return PUBLIC_DOMAIN_OWNER
        if source.get("creator_approved") and source.get("identity_hash") and source.get("primary_x_handle"):
            return await self.vault_lifecycle.beneficiaries.ensure_provisioned(
                post_id=f"seed:{source['discovery_asset_id']}",
                identity_hash=str(source["identity_hash"]),
                username=str(source["primary_x_handle"]),
            )
        # Public-domain works, and works whose creator isn't approved yet, are owned by the keyless
        # public-domain address: nobody is paid until a rights dispute names the real owner.
        return PUBLIC_DOMAIN_OWNER

    async def _process_resolve_media_asset(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)

        request_id = str(payload.get("request_id") or job.get("post_id") or "")
        fp_hex = str(payload.get("observed_fingerprint_commitment") or "")
        content_hex = str(payload.get("content_commitment") or "")
        media_type = int(payload.get("media_type") or 1)
        submitter = str(payload.get("submitter") or "")

        if not request_id or not fp_hex:
            raise ValueError("resolve_media_asset requires request_id and observed_fingerprint_commitment")

        if media_type == 3:
            public_url = str(
                payload.get("source_url")
                or payload.get("sourceUrl")
                or (payload.get("media_urls") or [None])[0]
                or ""
            ) or None
            try:
                source_access = await fetch_audio_source(
                    content_commitment=f"0x{content_hex.removeprefix('0x')}",
                    resolution_request_id=request_id,
                    platform_id=payload.get("platform_id"),
                    public_url=public_url,
                )
                source_url = str(source_access.get("sourceUrl") or "")
                if not source_url:
                    raise MediaNotReadyError("audio-source-lease", message="audio source lease missing URL")
                analysis = await fetch_and_analyze_standalone_audio(
                    source_url=source_url,
                    content_commitment_hex=content_hex,
                    observed_fingerprint_commitment_hex=fp_hex,
                )
            except Exception as exc:
                if not _is_media_not_ready(exc):
                    raise
                attempts = int(job.get("attempts") or 1)
                raise RequeueJob(
                    "audio source is not ready",
                    payload,
                    delay_seconds=min(120, 15 * (2 ** max(0, attempts - 1))),
                ) from exc
            payload["_registration_similarity"] = {
                "media_id": analysis.media_id,
                "matches": list(analysis.match_scores),
            }
            owner = str(source_access.get("ownerWalletAddress") or "")
            if owner and owner != submitter:
                raise ValueError("audio source owner does not match chain submitter")
            if source_access.get("rightsIntent"):
                payload["rights_intent"] = source_access.get("rightsIntent") or {}
            if source_access.get("walletSignature"):
                payload["wallet_signature"] = source_access.get("walletSignature") or ""

        try:
            await self._finalize_media_resolution(
                request_id=request_id,
                fp_hex=fp_hex,
                content_hex=content_hex,
                media_type=media_type,
                submitter=submitter,
                payload=payload,
            )
        except SignatureCheckUnavailable as exc:
            raise RequeueJob(str(exc), payload, delay_seconds=30) from exc

    async def _process_finalize_derivative(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        pending_input = PendingAssetInput(
            content_commitment=bytes.fromhex(str(payload.get("content_commitment") or "")),
            media_type=int(payload.get("media_type") or 1),
        )
        parents = [
            ParentEdgeInput(
                parent_asset_id=str(p["parent_asset_id"]),
                license_instance_id=str(p["license_instance_id"]),
                template_version_id=str(p["template_version_id"]),
                relationship_type=int(p.get("relationship_type") or 1),
            )
            for p in (payload.get("parents") or [])
        ]
        recipe = build_derivative_finalize_ptb(pending_input, parents)
        tx = self.submitter.submit_ptb(recipe.to_dict()["steps"])
        child_id = (tx.get("created_objects") or {}).get(len(recipe.steps) - 1)
        if child_id and parents:
            for edge in parents:
                self.derivative_edges.record(
                    self.network,
                    {
                        "parent_asset_id": edge.parent_asset_id,
                        "child_asset_id": child_id,
                        "relationship_type": edge.relationship_type,
                        "license_instance_id": edge.license_instance_id,
                        "template_version_id": edge.template_version_id,
                        "tx_digest": tx.get("tx_hash"),
                    },
                )

    async def _process_finalize_original(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        pending_input = PendingAssetInput(
            content_commitment=bytes.fromhex(str(payload.get("content_commitment") or "")),
            media_type=int(payload.get("media_type") or 1),
        )
        recipe = build_original_finalize_ptb(pending_input)
        self.submitter.submit_ptb(recipe.to_dict()["steps"])

    async def _process_materialize_policy(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        asset_id = str(payload.get("asset_id") or "")
        if not asset_id:
            raise ValueError("materialize_policy requires asset_id")
        mc = build_materialize_initial_resolved_policy_move_call(asset_id)
        self.submitter.submit_move_call(mc)

    async def _process_refresh_post_usage_decisions(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        post_id = str(payload.get("post_id") or job.get("post_id") or "")
        bindings_payload = payload.get("bindings") or []
        binding_ids = [int(b) for b in (payload.get("binding_ids") or [])]
        oracle_address = os.getenv("MYSO_POC_ORACLE_ADDRESS", "")
        if not oracle_address and self.submitter.client:
            oracle_address = self.submitter.client.wallet.get_address()
        if not post_id or (not bindings_payload and not binding_ids) or not oracle_address:
            raise ValueError(
                "refresh_post_usage_decisions requires post_id, bindings or binding_ids, oracle"
            )
        if bindings_payload:
            bindings = [
                EmbeddedAssetBinding(
                    binding_id=int(b.get("binding_id") or b.get("bindingId") or 0),
                    source_asset_id=str(b.get("source_asset_id") or b.get("sourceAssetId") or ""),
                    usage_class=int(b.get("usage_class") or b.get("usageClass") or 1),
                    stem=int(b.get("stem") or 0),
                    media_component=int(b.get("media_component") or b.get("mediaComponent") or 0),
                )
                for b in bindings_payload
            ]
        else:
            bindings = []
            for bid in binding_ids:
                source = str(payload.get("source_asset_id") or "")
                bindings.append(
                    EmbeddedAssetBinding(
                        binding_id=bid,
                        source_asset_id=source,
                        usage_class=1,
                        stem=0,
                        media_component=0,
                    )
                )
        steps = build_refresh_post_usage_decisions_ptb(
            oracle_address=oracle_address,
            post_id=post_id,
            bindings=bindings,
        )
        tx = self.submitter.submit_ptb(steps)
        gql = fetch_post_playback_policy(self.profile, post_id)
        if gql:
            self.post_enforcement.upsert(
                self.network,
                {
                    "post_id": post_id,
                    "bindings_json": gql.get("embeddedBindings") or [],
                    "usage_decisions_json": gql.get("usageDecisions") or [],
                    "usage_denials_json": gql.get("usageDenials") or [],
                    "playback_policy_json": gql.get("playbackPolicy") or {},
                    "tx_digest": tx.get("tx_hash"),
                },
            )

    async def _poll_media_asset_rights_governance(self) -> None:
        while True:
            try:
                await self._poll_media_asset_rights_governance_once()
            except Exception as exc:
                logger.exception(
                    "Media asset rights governance poll failed",
                    network=self.network,
                    error=str(exc),
                )
            await asyncio.sleep(max(5, POC_GOV_POLL_INTERVAL_SECS))

    async def _poll_media_asset_rights_governance_once(self) -> None:
        if not os.getenv("POC_GOVERNANCE_REGISTRY_ID", "").strip():
            return
        now_ms = int(time.time() * 1000)
        voting = fetch_poc_governance_proposals(
            self.profile, status=PROPOSAL_STATUS_COMMUNITY_VOTING, limit=20
        )
        for proposal in voting:
            if not is_media_asset_rights_proposal(proposal):
                continue
            voting_end = proposal.get("votingEndTime")
            if voting_end is None or int(voting_end) > now_ms:
                continue
            proposal_id = str(proposal["proposalId"])
            media_asset_id = str(proposal.get("referenceId") or "")
            if not media_asset_id:
                continue
            if self.jobs.has_active_job_for_proposal(
                self.network, "poc_gov_finalize_rights", proposal_id
            ):
                continue
            self.jobs.enqueue(
                self.network,
                media_asset_id,
                job_type="poc_gov_finalize_rights",
                payload={
                    "proposal_id": proposal_id,
                    "media_asset_id": media_asset_id,
                },
            )
            logger.info(
                "Enqueued media asset rights finalize job",
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
            )

        approved = fetch_poc_governance_proposals(
            self.profile, status=PROPOSAL_STATUS_APPROVED, limit=20
        )
        for proposal in approved:
            if not is_media_asset_rights_proposal(proposal):
                continue
            proposal_id = str(proposal["proposalId"])
            media_asset_id = str(proposal.get("referenceId") or "")
            if not media_asset_id:
                continue
            bundle = self.rights_bundles.get(proposal_id)
            if not bundle or str(bundle.get("status")) != "pending":
                continue
            if self.jobs.has_active_job_for_proposal(
                self.network, "poc_gov_implement_rights", proposal_id
            ):
                continue
            self.jobs.enqueue(
                self.network,
                media_asset_id,
                job_type="poc_gov_implement_rights",
                payload={
                    "proposal_id": proposal_id,
                    "media_asset_id": media_asset_id,
                    "reasoning": proposal.get("description") or "",
                },
            )
            logger.info(
                "Enqueued media asset rights implement job",
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
            )

        rejected = fetch_poc_governance_proposals(
            self.profile, status=PROPOSAL_STATUS_REJECTED, limit=20
        )
        for proposal in rejected:
            if not is_media_asset_rights_proposal(proposal):
                continue
            proposal_id = str(proposal["proposalId"])
            bundle = self.rights_bundles.get(proposal_id)
            if bundle and str(bundle.get("status")) == "pending":
                self.rights_bundles.mark_status(proposal_id, "rejected")

        implemented = fetch_poc_governance_proposals(
            self.profile, status=PROPOSAL_STATUS_IMPLEMENTED, limit=20
        )
        for proposal in implemented:
            if not is_media_asset_rights_proposal(proposal):
                continue
            proposal_id = str(proposal["proposalId"])
            bundle = self.rights_bundles.get(proposal_id)
            if bundle and str(bundle.get("status")) == "pending":
                self.rights_bundles.mark_status(proposal_id, "implemented")

    async def _process_poc_gov_finalize_rights(self, job: dict) -> None:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        proposal_id = str(payload["proposal_id"])
        media_asset_id = str(payload["media_asset_id"])
        move_call = build_finalize_media_asset_rights_governance_move_call(
            proposal_id=proposal_id,
            media_asset_id=media_asset_id,
        )
        self.submitter.submit_move_call(move_call)

    def _rights_implement_move_call(
        self,
        *,
        proposal_id: str,
        media_asset_id: str,
        claims: list,
        usage_grants: list,
        reasoning: str,
        evidence_urls: list[str] | None,
        target: dict,
    ) -> dict:
        from app.chain.ptb_builder import extract_event_field
        from app.services.myso_client import _normalize_object_id
        from app.services.poc_chain_helpers import (
            fetch_profile_for_username,
            fetch_username_beneficiary_by_identity,
            fetch_username_beneficiary_by_username,
        )

        kind = int(target["target_kind"])
        profile = self.submitter.profile
        committed = _normalize_object_id(str(target["beneficiary_address"]))

        if kind == TARGET_KIND_WALLET:
            return build_implement_media_asset_rights_move_call(
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
                claims=claims,
                usage_grants=usage_grants,
                reasoning=reasoning,
                evidence_urls=evidence_urls,
            )

        if kind == TARGET_KIND_VAULT:
            vault_id = target.get("vault_id")
            if not vault_id:
                raise ValueError(f"kind 1 bundle {proposal_id} is missing target_vault_id")
            return build_implement_media_asset_rights_to_beneficiary_move_call(
                profile=profile,
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
                vault_id=str(vault_id),
                claims=claims,
                usage_grants=usage_grants,
                reasoning=reasoning,
            )

        if kind == TARGET_KIND_ONCHAIN_USERNAME:
            username = str(target.get("username") or "")
            existing = fetch_username_beneficiary_by_username(profile, username)
            if existing and existing.get("beneficiaryId"):
                found = _normalize_object_id(str(existing.get("beneficiaryAddress") or ""))
                if found != committed:
                    raise ValueError(
                        f"username beneficiary for {username} does not match the committed address"
                    )
                return build_implement_media_asset_rights_to_onchain_username_move_call(
                    profile=profile,
                    proposal_id=proposal_id,
                    media_asset_id=media_asset_id,
                    beneficiary_id=str(existing["beneficiaryId"]),
                    username=username,
                    claims=claims,
                    usage_grants=usage_grants,
                    reasoning=reasoning,
                )
            registered = fetch_profile_for_username(profile, username)
            if not registered:
                raise ValueError(
                    f"kind 2 username {username} has no beneficiary and no profile"
                )
            owner = _normalize_object_id(registered["owner"])
            if owner != committed:
                raise ValueError(
                    f"profile owner for {username} does not match the committed address"
                )
            return build_implement_media_asset_rights_to_profile_username_move_call(
                profile=profile,
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
                profile_id=registered["profile_id"],
                username=username,
                claims=claims,
                usage_grants=usage_grants,
                reasoning=reasoning,
            )

        if kind == TARGET_KIND_OFFCHAIN:
            username = str(target.get("username") or "")
            identity_hash = str(target.get("identity_hash") or "")
            source = int(target["identity_source"]) if target.get("identity_source") is not None else 1
            existing = fetch_username_beneficiary_by_identity(
                profile, identity_hash, identity_source=source
            )
            beneficiary_id = str(existing["beneficiaryId"]) if existing and existing.get("beneficiaryId") else None
            if beneficiary_id:
                found = _normalize_object_id(str(existing.get("beneficiaryAddress") or ""))
                if found != committed:
                    raise ValueError(
                        "identity beneficiary does not match the committed address"
                    )
            else:
                if not username.startswith("x_"):
                    raise RuntimeError(
                        "kind 3 identity is not indexed yet; retry implement after the existing vault is visible"
                    )
                created = self.submitter.create_username_beneficiary(
                    username=username,
                    identity_hash=identity_hash,
                    required_x_handle=username[2:],
                )
                beneficiary_id = extract_event_field(
                    created, "UsernameBeneficiaryProvisionedEvent", "beneficiary_id"
                )
                if not beneficiary_id:
                    raise RuntimeError(
                        "username beneficiary was created but its id was not in the transaction events; retry implement"
                    )
            return build_implement_media_asset_rights_to_offchain_identity_move_call(
                profile=profile,
                proposal_id=proposal_id,
                media_asset_id=media_asset_id,
                beneficiary_id=str(beneficiary_id),
                username=username,
                claims=claims,
                usage_grants=usage_grants,
                reasoning=reasoning,
            )

        raise ValueError(f"unknown rights target kind {kind}")

    async def _process_poc_gov_implement_rights(self, job: dict) -> None:
        import json

        payload = job.get("payload") or {}
        if isinstance(payload, str):
            payload = json.loads(payload)
        proposal_id = str(payload["proposal_id"])
        media_asset_id = str(payload["media_asset_id"])
        bundle = self.rights_bundles.get(proposal_id)
        if not bundle:
            raise ValueError(f"no rights bundle stored for proposal {proposal_id}")
        if str(bundle.get("status")) != "pending":
            logger.info(
                "Skipping implement; bundle already processed",
                proposal_id=proposal_id,
                status=bundle.get("status"),
            )
            return

        claims_bcs = bundle["claims_bcs"]
        grants_bcs = bundle["usage_grants_bcs"]
        if isinstance(claims_bcs, memoryview):
            claims_bcs = claims_bcs.tobytes()
        if isinstance(grants_bcs, memoryview):
            grants_bcs = grants_bcs.tobytes()
        claims = decode_claims_vector_bcs(bytes(claims_bcs))
        usage_grants = decode_usage_grants_vector_bcs(bytes(grants_bcs))
        commitment = bundle["claims_commitment"]
        if isinstance(commitment, memoryview):
            commitment = commitment.tobytes()
        target = target_from_bundle_row(bundle)
        expected = commitment_for_resolution(claims, usage_grants, target)
        if bytes(commitment) != expected:
            raise ValueError(
                f"rights resolution commitment mismatch for proposal {proposal_id}: "
                f"stored={bytes(commitment).hex()} computed={expected.hex()}"
            )

        reasoning = str(payload.get("reasoning") or "DAO approved media asset rights update")
        move_call = self._rights_implement_move_call(
            proposal_id=proposal_id,
            media_asset_id=media_asset_id,
            claims=claims,
            usage_grants=usage_grants,
            reasoning=reasoning,
            evidence_urls=payload.get("evidence_urls"),
            target=target,
        )
        self.submitter.submit_move_call(move_call)
        self.rights_bundles.mark_status(proposal_id, "implemented")

        if POC_POST_REFRESH_AFTER_RIGHTS:
            await self._enqueue_post_refresh_for_asset(media_asset_id)

    async def _enqueue_post_refresh_for_asset(self, media_asset_id: str) -> None:
        usages = fetch_media_asset_usages(self.profile, media_asset_id, limit=100)
        for usage in usages:
            if int(usage.get("containerType") or 0) != 1:
                continue
            post_id = str(usage.get("containerId") or "")
            if not post_id:
                continue
            post_data = fetch_post_playback_policy(self.profile, post_id)
            if not post_data:
                continue
            bindings = post_data.get("embeddedBindings") or []
            relevant = [
                b
                for b in bindings
                if str(b.get("sourceAssetId") or "") == media_asset_id
            ]
            if not relevant:
                continue
            self.jobs.enqueue(
                self.network,
                post_id,
                job_type="refresh_post_usage_decisions",
                payload={
                    "post_id": post_id,
                    "bindings": relevant,
                },
            )
            logger.info(
                "Enqueued post refresh after rights implement",
                post_id=post_id,
                media_asset_id=media_asset_id,
            )

    async def _process_analyze_composition(self, job: dict) -> None:
        post_id = job["post_id"]
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        await self._compose_post(post_id=post_id, payload=payload, attach_ids=[], unresolved_count=0)

    def _post_media_asset_ids(self, post_id: str, payload: dict) -> list[str]:
        """The post's on-chain asset list; the analysis must match it exactly, in order."""
        if self.submitter.client:
            fields, err = self.submitter.client.fetch_post_fields(post_id)
            if fields and not err and isinstance(fields.get("media_asset_ids"), list):
                return [str(a) for a in fields["media_asset_ids"] if a]
        ids = payload.get("existing_media_asset_ids")
        if ids is None:
            ids = payload.get("media_asset_ids")
        if ids is None:
            ids = (self.posts.get(self.network, post_id) or {}).get("media_asset_ids")
        return [str(a) for a in (ids or []) if a]

    def _load_composition_asset(self, asset_id: str) -> dict:
        """Oracle row merged with the on-chain MediaAsset (chain wins for versions and lineage)."""
        row = self.media_assets.get(self.network, asset_id) or {}
        chain: dict = {}
        if self.submitter.client:
            fields, err = self.submitter.client.fetch_post_fields(asset_id)
            chain = fields if fields and not err else {}
        if not row and not chain:
            raise ValueError(f"media asset {asset_id} not found in the oracle store or on chain")

        def pick(key: str, default):
            value = chain.get(key)
            if value is None:
                value = row.get(key)
            return default if value is None else value

        license_bps = None
        for rel in chain.get("derivative_relationships") or []:
            fields = rel.get("fields", rel) if isinstance(rel, dict) else {}
            if fields.get("parent_share_bps") is not None:
                license_bps = int(fields["parent_share_bps"])
                break
        metadata = row.get("metadata") or {}
        lineage = _move_option_id(chain.get("lineage_parent_id")) if chain else row.get("lineage_parent_id")
        return {
            "asset_id": asset_id,
            "media_type": int(pick("media_type", 1)),
            "rights_version": int(pick("rights_version", 1)),
            "economics_version": int(pick("economics_version", 1)),
            "authorization_version": int(pick("authorization_version", 1)),
            "originality_status": int(pick("originality_status", ORIGINALITY_ORIGINAL)),
            "lineage_parent_id": lineage,
            "creators": list(pick("creators", []) or []),
            "beneficiaries": list(pick("beneficiaries", []) or []),
            "rights_json": row.get("rights_json") or {},
            "license_compensation_bps": license_bps,
            "usage_grants": live_usage_grants(chain, row),
            "usage_paused": bool(chain.get("future_usage_paused")),
            "sounds": list(metadata.get("sounds") or []),
            "heard_songs": metadata.get("heard_songs"),
            "duration_s": metadata.get("duration_s"),
        }

    async def _compose_post(
        self,
        *,
        post_id: str,
        payload: dict,
        attach_ids: list[str],
        unresolved_count: int,
    ) -> None:
        media_asset_roles = payload.get("media_asset_roles") or {}
        audio_edit_recipe = payload.get("audio_edit_recipe")

        onchain_ids = self._post_media_asset_ids(post_id, payload)
        attach = [a for a in attach_ids if a not in onchain_ids]
        if not onchain_ids and not attach:
            raise ValueError("analyze_composition requires media_asset_ids")
        states = {a: self._load_composition_asset(a) for a in onchain_ids + attach}
        own_clips = {
            str(a)
            for ids in (attach_ids, payload.get("existing_media_asset_ids"), payload.get("media_asset_ids"))
            for a in ids or []
        }
        # What each of the post's own videos was heard to play; None for one never listened to.
        listened = [
            s["heard_songs"] for a, s in states.items() if a in own_clips and s["media_type"] == MEDIA_TYPE_VIDEO
        ]
        fully_listened = bool(listened) and unresolved_count == 0 and None not in listened
        heard_sections: dict[str, list] = {}
        for state in states.values():
            for sound in state["sounds"]:
                heard_sections.setdefault(str(sound["asset_id"]), []).extend(sound["sections"])
        for asset_id in heard_sections:
            if asset_id not in states and len(states) < MAX_POST_ASSETS:
                states[asset_id] = self._load_composition_asset(asset_id)
                attach.append(asset_id)
        media_asset_ids = list(states)
        replied_to = self._parent_post_asset_ids(payload.get("parent_post_id"))

        await event_bus.publish(
            "post.analysis.started",
            {"network": self.network, "post_id": post_id, "mode": "composition"},
        )
        self.posts.update_status(self.network, post_id, analysis_status="analyzing")

        post = self.posts.get(self.network, post_id) or {"post_id": post_id}
        owner = post_owner(post) or (str(payload.get("submitter") or "") or None)
        cfg = self.submitter.get_poc_config()
        self.config_cache.set(self.network, cfg)

        clips = post_clips(states, own_clips)
        post_length = post_length_seconds(clips)

        asset_inputs: list[AssetVersionInput] = []
        manifest_entries: list[AssetVersionInput] = []
        usage_classes: dict[str, int] = {}
        media_types: dict[str, int] = {}
        evidence_by_asset: dict[str, dict] = {}
        not_detected: set[str] = set()
        contains_derivatives = False
        reasoning_parts: list[str] = []
        evidence: list[str] = []

        for idx, asset_id in enumerate(media_asset_ids):
            state = states[asset_id]
            media_type = state["media_type"]
            role_value = media_asset_roles.get(asset_id) if isinstance(media_asset_roles, dict) else None
            role = (
                str(role_value.get("role") or "")
                if isinstance(role_value, dict)
                else str(role_value or "")
            )
            usage_class = (
                USAGE_MUSIC_SOUNDTRACK
                if role == "soundtrack" or media_type == 3
                else USAGE_SOCIAL_POST
            )
            # A video the post itself shows stays a clip even when another clip shares its sound.
            heard = (
                asset_id in heard_sections
                and role != "soundtrack"
                and (media_type == MEDIA_TYPE_AUDIO or asset_id not in own_clips)
            )
            if heard and media_type != MEDIA_TYPE_AUDIO:
                # A reply plays the video it answers, which is a remix; any other post borrows its sound.
                usage_class = USAGE_REMIX if asset_id in replied_to else USAGE_MUSIC_SOUNDTRACK
            if heard:
                # Found by listening, not declared: always credited, and the contract mutes it when
                # its owner doesn't allow the use.
                evidence_by_asset[asset_id] = {"source": "detected", "sections": heard_sections[asset_id]}
                reasoning_parts.append(f"sound from asset {asset_id} at {_sections_text(heard_sections[asset_id])}")
            else:
                if usage_class == USAGE_MUSIC_SOUNDTRACK and not audio_edit_recipe:
                    raise ValueError("soundtrack asset requires canonical audio_edit_recipe evidence")
                if state["rights_json"] and not usage_permitted(state["rights_json"], usage_class):
                    raise ValueError(f"asset {asset_id} does not permit usage class {usage_class}")
                if usage_class == USAGE_MUSIC_SOUNDTRACK:
                    evidence_by_asset[asset_id] = audio_edit_recipe
                    if fully_listened and not any(asset_id in songs for songs in listened):
                        not_detected.add(asset_id)
                        reasoning_parts.append(f"declared song {asset_id} not detected")
                if state["originality_status"] == ORIGINALITY_DERIVATIVE:
                    contains_derivatives = True

            # Similarity was decided once, at registration; the redirect follows the asset's
            # lineage. A song earns its license share only when it was heard, declared or not.
            beneficiary = None
            share_bps = 0
            if heard or (usage_class == USAGE_MUSIC_SOUNDTRACK and asset_id in heard_sections):
                source_creator = _first_address(state["beneficiaries"]) or _first_address(state["creators"])
                if (
                    source_creator
                    and not addresses_equal(source_creator, owner)
                    and not addresses_equal(source_creator, PUBLIC_DOMAIN_OWNER)
                    and not state["usage_paused"]
                ):
                    share_bps = (
                        soundtrack_license_bps(state["usage_grants"])
                        if media_type == MEDIA_TYPE_AUDIO
                        else redirect_share_bps(cfg, embedded_audio_only=True)
                    )
                    beneficiary = source_creator if share_bps else None
            elif usage_class != USAGE_MUSIC_SOUNDTRACK:
                source_creator = None
                parent_id = state["lineage_parent_id"]
                if parent_id and parent_id != asset_id:
                    parent = self._load_composition_asset(parent_id)
                    source_creator = _first_address(parent["beneficiaries"]) or _first_address(parent["creators"])
                elif owner and state["creators"] and not any(
                    addresses_equal(c, owner) for c in state["creators"]
                ):
                    # Exact-fingerprint link straight to someone else's asset.
                    source_creator = _first_address(state["beneficiaries"]) or _first_address(state["creators"])
                if addresses_equal(source_creator, PUBLIC_DOMAIN_OWNER):
                    reasoning_parts.append(f"asset {asset_id} is public domain; no redirect")
                elif source_creator and not addresses_equal(source_creator, owner):
                    beneficiary = source_creator
                    share_bps = redirect_share_bps(
                        cfg,
                        license_compensation_bps=state["license_compensation_bps"],
                    )
                    reasoning_parts.append(f"asset {asset_id} derives from work by {source_creator}")

            if share_bps > 0:
                if asset_id in heard_sections:
                    coverage = sound_coverage(heard_sections[asset_id], post_length)
                    covered = heard_seconds(heard_sections[asset_id]) if post_length else None
                elif usage_class == USAGE_MUSIC_SOUNDTRACK:
                    # A declared soundtrack plays under the whole post.
                    coverage, covered = 1.0, None
                elif asset_id in own_clips:
                    coverage = clip_coverage(state, clips, post_length)
                    covered = float(state.get("duration_s") or 0) if post_length else None
                else:
                    coverage, covered = 1.0, None
                share_bps = weighted_share_bps(share_bps, coverage, covered)
                reasoning_parts.append(f"asset {asset_id} covers {coverage:.0%} of the post")
                if share_bps == 0:
                    beneficiary = None

            asset_inputs.append(
                AssetVersionInput(
                    asset_id=asset_id,
                    rights_version=state["rights_version"],
                    economics_version=state["economics_version"],
                    authorization_version=state["authorization_version"],
                    usage_class=usage_class,
                    share_bps=share_bps,
                    beneficiary=beneficiary,
                    source_asset_id=asset_id,
                )
            )
            usage_classes[asset_id] = usage_class
            media_types[asset_id] = media_type
            if share_bps > 0 and beneficiary:
                manifest_entries.append(asset_inputs[-1])

            self.asset_usages.record(
                self.network,
                {
                    "asset_id": asset_id,
                    "container_id": post_id,
                    "container_type": 1,
                    "usage_class": usage_class,
                    "position": idx,
                },
            )

        contains_unresolved = unresolved_count > 0
        if contains_unresolved:
            reasoning_parts.append(f"{unresolved_count} clip(s) still waiting on registration")
        reasoning = truncate_reasoning(
            "; ".join(reasoning_parts) or "Composition analysis complete.",
            int(cfg.get("max_reasoning_length") or 5000),
        )
        evidence = truncate_evidence_urls(evidence, int(cfg.get("max_evidence_urls") or 10)) or None

        spt_pool_id = payload.get("spt_id")
        if not spt_pool_id and self.submitter.client:
            fields, _ = self.submitter.client.fetch_post_fields(post_id)
            spt_pool_id = self.submitter.client.extract_spt_pool_id(fields or {})
        # enable_spt_for_post stores a ReservationPool. The sync entry needs a TokenPool.
        if spt_pool_id and self.submitter.client:
            kind = self.submitter.client.object_type(str(spt_pool_id)) or ""
            if "::social_proof_tokens::TokenPool" not in kind:
                spt_pool_id = None

        composition = build_composition_submission(
            post_id=post_id,
            assets=asset_inputs,
            manifest_entries=manifest_entries or None,
            derivative_redirection_target=DERIVATIVE_TARGET_WALLET,
            max_embedded_asset_redirect_bps=int(cfg.get("max_embedded_asset_redirect_bps") or 5000),
            contains_derivatives=contains_derivatives,
            contains_unresolved_assets=contains_unresolved,
            reasoning=reasoning,
            evidence_urls=evidence,
            spt_pool_id=str(spt_pool_id) if spt_pool_id else None,
            owner=owner,
        )
        bindings: list[EmbeddedAssetBinding] = []
        oracle_address = os.getenv("MYSO_POC_ORACLE_ADDRESS", "")
        if not oracle_address and self.submitter.client:
            oracle_address = self.submitter.client.wallet.get_address()
        for asset_id in media_asset_ids:
            usage_class = usage_classes[asset_id]
            media_type = media_types[asset_id]
            component = (
                MEDIA_COMPONENT_AUDIO_NOT_DETECTED
                if asset_id in not_detected
                else MEDIA_COMPONENT_AUDIO
                if asset_id in evidence_by_asset or media_type == 3
                else MEDIA_COMPONENT_VIDEO
                if media_type == 2
                else MEDIA_COMPONENT_IMAGE
            )
            bindings.append(
                EmbeddedAssetBinding(
                    binding_id=deterministic_binding_id(post_id, str(asset_id), usage_class),
                    source_asset_id=str(asset_id),
                    usage_class=usage_class,
                    stem=0,
                    media_component=component,
                    evidence_commitment=audio_edit_recipe_commitment(evidence_by_asset.get(asset_id)),
                )
            )
        calls = build_attach_and_analyze_calls(composition, attach)
        if bindings and oracle_address:
            calls.append(
                build_record_embedded_bindings_move_call(
                    oracle_address=oracle_address,
                    post_id=post_id,
                    bindings=bindings,
                )
            )
            manifest_entries_out = (composition.manifest or {}).get("entries") or []
            if manifest_entries_out:
                calls.append(
                    build_submit_candidate_revenue_manifest_move_call(
                        oracle_address=oracle_address,
                        post_id=post_id,
                        manifest_entries=manifest_entries_out,
                        manifest_version=1,
                    )
                )
        tx = self.submitter.submit_move_call_batch(calls)
        failure = _tx_failure(tx)
        if failure:
            if _is_dispute_in_progress_abort(failure):
                raise CompositionDeferredForDispute(post_id, payload)
            raise RuntimeError(f"composition transaction failed: {failure}")
        tx_digest = tx.get("tx_hash")

        if bindings and oracle_address:
            self.jobs.enqueue(
                self.network,
                post_id,
                job_type="refresh_post_usage_decisions",
                payload={
                    "post_id": post_id,
                    "bindings": [
                        {
                            "binding_id": b.binding_id,
                            "source_asset_id": b.source_asset_id,
                            "usage_class": b.usage_class,
                            "stem": b.stem,
                            "media_component": b.media_component,
                            "evidence_commitment": (
                                b.evidence_commitment.hex() if b.evidence_commitment else None
                            ),
                        }
                        for b in bindings
                    ],
                    "composition_tx": tx_digest,
                    "bindings_tx": tx_digest,
                },
            )

        self.composition_records.insert(
            self.network,
            {
                "post_id": post_id,
                "composition_status": composition.composition_status,
                "monetization_status": composition.monetization_status,
                "analysis_json": composition.analysis,
                "manifest_json": composition.manifest,
                "reasoning": reasoning,
                "evidence_urls": evidence or [],
                "contains_derivatives": contains_derivatives,
                "contains_unresolved_assets": contains_unresolved,
                "tx_digest": tx_digest,
            },
        )
        self.posts.update_status(
            self.network,
            post_id,
            analysis_status="attested",
            tx_digest=tx_digest,
        )
        await event_bus.publish(
            "post.attestation.submitted",
            {"network": self.network, "post_id": post_id, "tx_digest": tx_digest, "mode": "composition"},
        )
        await event_bus.publish(
            "post.attestation.confirmed",
            {
                "network": self.network,
                "post_id": post_id,
                "tx_digest": tx_digest,
                "composition_status": composition.composition_status,
                "monetization_status": composition.monetization_status,
                "contains_unresolved_assets": contains_unresolved,
            },
        )

    async def _process_claim(self, job: dict) -> dict:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        identity_hash = payload.get("identity_hash")
        claimant = payload.get("claimant_address")
        beneficiary_id = payload.get("beneficiary_id")
        if not identity_hash or not claimant:
            raise ValueError("claim_beneficiary job requires identity_hash and claimant_address")

        if not beneficiary_id:
            from app.services.poc_chain_helpers import resolve_beneficiary_object_for_identity

            beneficiary_id = resolve_beneficiary_object_for_identity(
                self.profile, str(identity_hash)
            )
        if not beneficiary_id:
            raise ValueError(f"Could not resolve beneficiary object for identity {identity_hash}")

        from app.services.poc_identity import IdentityVerifier

        verifier = IdentityVerifier(self.network)
        verified = verifier.verify_claim(
            beneficiary_id=str(beneficiary_id),
            wallet=str(claimant),
            identity_hash=str(identity_hash),
            attested_x_handle=payload.get("attested_x_handle"),
            oauth_token=payload.get("oauth_token"),
            session_jwt=payload.get("session_jwt"),
            mock_headers=payload.get("mock_headers") or {},
            display_name=str(payload.get("display_name") or ""),
            bio=str(payload.get("bio") or ""),
            profile_picture_url=str(payload.get("profile_picture_url") or ""),
            cover_photo_url=str(payload.get("cover_photo_url") or ""),
        )

        result = await self.beneficiaries.claim(
            str(identity_hash),
            str(claimant),
            beneficiary_id=str(beneficiary_id),
            evidence_hash=verified.evidence_hash,
            attested_x_handle=verified.attested_x_handle,
            display_name=verified.display_name,
            bio=verified.bio,
            profile_picture_url=verified.profile_picture_url,
            cover_photo_url=verified.cover_photo_url,
        )
        tx = result.get("tx_hash")
        discovery_asset_id = payload.get("discovery_asset_id")
        await self.vault_lifecycle.mark_claimed(
            identity_hash=str(identity_hash),
            claimant_address=str(claimant),
            discovery_asset_id=str(discovery_asset_id) if discovery_asset_id else None,
        )
        await event_bus.publish(
            "beneficiary.claim.completed",
            {
                "network": self.network,
                "identity_hash": identity_hash,
                "claimant_address": claimant,
                "tx_digest": tx,
                "verifier": verified.verifier,
                **(result.get("claim_outcome") or {}),
            },
        )
        return {"tx_digest": tx, **(result.get("claim_outcome") or {})}

    async def _process_beneficiary_transfer_proposal(self, job: dict) -> dict:
        payload = job.get("payload") or {}
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        identity_hash = str(payload.get("identity_hash") or "")
        beneficiary_id = str(payload.get("beneficiary_id") or "")
        verified_wallet = str(payload.get("verified_wallet") or "")
        recipient = str(payload.get("recipient_address") or "")
        attested_handle = str(payload.get("attested_x_handle") or "")
        evidence_hash_hex = str(payload.get("evidence_hash") or "")
        if not all((identity_hash, beneficiary_id, verified_wallet, recipient, attested_handle, evidence_hash_hex)):
            raise ValueError("beneficiary transfer proposal requires identity, beneficiary, verified wallet and recipient")
        from app.services.poc_identity import IdentityVerifier

        verified = IdentityVerifier(self.network).verify_beneficiary_transfer(
            beneficiary_id=beneficiary_id,
            verified_wallet=verified_wallet,
            recipient=recipient,
            identity_hash=identity_hash,
            attested_x_handle=attested_handle,
            evidence_hash=evidence_hash_hex,
        )
        result = await self.beneficiaries.propose_transfer(
            beneficiary_id=beneficiary_id,
            recipient=recipient,
            evidence_hash=verified.evidence_hash,
            attested_x_handle=verified.attested_x_handle,
            identity_hash=identity_hash,
        )
        await event_bus.publish(
            "beneficiary.transfer.proposal.completed",
            {
                "network": self.network,
                "identity_hash": identity_hash,
                "beneficiary_id": beneficiary_id,
                "verified_wallet": verified_wallet,
                "recipient": recipient,
                "tx_digest": result.get("tx_hash"),
                "verifier": verified.verifier,
            },
        )
        return {
            "tx_digest": result.get("tx_hash"),
            "beneficiary_id": beneficiary_id,
            "recipient_address": recipient,
        }


async def run_oracle_workers(networks: list[str]) -> None:
    workers = [OracleWorker(n) for n in networks]
    await asyncio.gather(*(w.run_forever() for w in workers))
