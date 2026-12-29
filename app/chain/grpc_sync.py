"""gRPC blockchain sync — ingests chain events and enqueues oracle jobs."""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone

import requests
import structlog

from app.chain.chain_types import CHECKPOINT_MARKER_EVENT, ChainEvent
from app.chain.event_parser import (
    infer_media_type,
    parse_post_created,
    parse_post_audio_metadata,
    parse_post_usage_rights,
    plan_post_media_jobs,
)
from app.chain.grpc_client import (
    GrpcChainClient,
    resolve_checkpoint_stream_id,
    resolve_event_stream_id,
    resolve_sync_mode,
    resolve_sync_start_checkpoint,
)
from app.chain.grpc_v2_client import GrpcV2Client
from app.db.oracle_repository import (
    ChainPostRepository,
    CheckpointRepository,
    DerivativeEdgeRepository,
    JobRepository,
    MediaAssetRepository,
    PendingDerivativeAssetRepository,
    PostEnforcementSnapshotRepository,
)
from app.chain.graphql_session import resolve_graphql_url
from app.network_config import load_network_profile
from app.services.events import event_bus

logger = structlog.get_logger()

_CURSOR_SAVE_INTERVAL_SECS = 2.0


def _oracle_submitter_address() -> str:
    explicit = os.getenv("MYSO_POC_ORACLE_ADDRESS", "").strip().lower()
    if explicit:
        return explicit
    try:
        from app.services.myso_wallet import load_oracle_wallet

        return load_oracle_wallet().get_address().strip().lower()
    except Exception:
        return ""


class GrpcSyncService:
    def __init__(self, network: str) -> None:
        self.network = network
        self.profile = load_network_profile(network)
        self.stream_id = resolve_event_stream_id(self.profile)
        self.checkpoint_stream_id = resolve_checkpoint_stream_id(self.profile)
        self.sync_mode = resolve_sync_mode(self.profile)
        self.client = GrpcChainClient(self.profile)
        self.posts = ChainPostRepository()
        self.checkpoints = CheckpointRepository()
        self.jobs = JobRepository()
        self.last_event_at: datetime | None = None
        self._last_saved_checkpoint: int | None = None
        self._last_save_monotonic = 0.0
        self._events_since_save = False
        self.media_assets = MediaAssetRepository()
        self.pending_assets = PendingDerivativeAssetRepository()
        self.derivative_edges = DerivativeEdgeRepository()
        self.post_enforcement = PostEnforcementSnapshotRepository()

    def _compute_lag(self, last: int) -> int:
        highest = self.client.last_highest_indexed_checkpoint
        if highest <= 0:
            return 0
        return max(0, highest - last)

    def _should_save_checkpoint(self) -> bool:
        # Each save is a DB round trip, which capped catch-up at ~25 checkpoints/s.
        # Save right after any checkpoint that carried events; otherwise throttle, since
        # replaying a few seconds of empty checkpoints after a restart is harmless.
        if self._events_since_save or self._last_saved_checkpoint is None:
            return True
        return time.monotonic() - self._last_save_monotonic >= _CURSOR_SAVE_INTERVAL_SECS

    async def _save_checkpoint(self, checkpoint_sequence: int, transaction_digest: str | None) -> None:
        self.checkpoints.save(
            self.network,
            checkpoint_sequence,
            stream_id=self.checkpoint_stream_id,
            last_transaction_digest=transaction_digest,
        )
        self._last_saved_checkpoint = checkpoint_sequence
        self._last_save_monotonic = time.monotonic()
        self._events_since_save = False
        self.last_event_at = datetime.now(timezone.utc)
        lag = self._compute_lag(checkpoint_sequence)
        await event_bus.publish(
            "sync.checkpoint",
            {
                "network": self.network,
                "stream_id": self.checkpoint_stream_id,
                "package_id": self.stream_id,
                "sync_mode": self.sync_mode,
                "checkpoint": checkpoint_sequence,
                "lag": lag,
                "highest_indexed_checkpoint": self.client.last_highest_indexed_checkpoint,
                "mock_mode": self.profile.grpc_sync.mock_mode,
            },
        )

    async def _resolve_start_checkpoint(self) -> int:
        cp = self.checkpoints.get(self.network, self.checkpoint_stream_id) or {}
        saved_raw = cp.get("checkpoint_sequence")
        saved = int(saved_raw) if saved_raw is not None else None
        start = resolve_sync_start_checkpoint(
            saved_checkpoint_sequence=saved,
            configured_start=self.profile.grpc_sync.start_checkpoint,
        )
        if self.sync_mode == "mock":
            return start
        try:
            v2 = GrpcV2Client(self.profile)
            try:
                tip = v2.get_chain_tip()
                self.client.last_highest_indexed_checkpoint = tip
                if saved is None and self.profile.grpc_sync.start_checkpoint is None and tip > 0:
                    # A first run starts at the tip: the GraphQL backfill before this already
                    # replayed every earlier post, and the node has pruned most old checkpoints.
                    logger.info("No saved sync cursor — starting at chain tip", network=self.network, chain_tip=tip)
                    self.checkpoints.save(self.network, tip, stream_id=self.checkpoint_stream_id)
                    return tip
                # A tip of 0 is no answer, not a restarted chain; keep the cursor.
                if tip > 0 and start > tip:
                    logger.warning(
                        "Saved checkpoint ahead of chain tip — resetting sync cursor",
                        network=self.network,
                        saved_checkpoint=start,
                        chain_tip=tip,
                    )
                    self.checkpoints.save(
                        self.network,
                        0,
                        stream_id=self.checkpoint_stream_id,
                    )
                    return 0
            finally:
                v2.close()
        except Exception as exc:
            logger.warning(
                "Could not verify chain tip for checkpoint reset",
                network=self.network,
                error=str(exc),
            )
        return start

    def _fetch_post_created_page(self, after: str | None) -> dict:
        query = """
        query PostCreated($type: String!, $after: String) {
          events(filter: { type: $type }, first: 50, after: $after) {
            pageInfo { hasNextPage endCursor }
            nodes {
              sequenceNumber
              transaction { digest effects { checkpoint { sequenceNumber } } }
              contents { json }
            }
          }
        }
        """
        resp = requests.post(
            resolve_graphql_url(self.profile),
            json={
                "query": query,
                "variables": {"type": f"{self.stream_id}::post::PostCreatedEvent", "after": after},
            },
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise RuntimeError(str(body["errors"]))
        return (body.get("data") or {}).get("events") or {}

    async def _backfill_posts_from_graphql(self) -> None:
        """Replay every PostCreatedEvent the GraphQL indexer has.

        The fullnode prunes old checkpoints, and catch-up skips a pruned checkpoint
        silently, so posts created before its retention window are never discovered
        from the chain. Posts already stored are ignored by upsert_discovered.
        """
        after: str | None = None
        seen = 0
        try:
            while True:
                page = await asyncio.to_thread(self._fetch_post_created_page, after)
                for node in page.get("nodes") or []:
                    payload = (node.get("contents") or {}).get("json") or {}
                    tx = node.get("transaction") or {}
                    checkpoint = ((tx.get("effects") or {}).get("checkpoint") or {}).get("sequenceNumber")
                    seen += 1
                    await self._handle_post_created(
                        ChainEvent(
                            event_type="PostCreatedEvent",
                            network=self.network,
                            checkpoint_sequence=int(checkpoint or 0),
                            transaction_digest=str(tx.get("digest") or ""),
                            payload=payload,
                            event_idx=int(node.get("sequenceNumber") or 0),
                        )
                    )
                info = page.get("pageInfo") or {}
                if not info.get("hasNextPage"):
                    break
                after = info.get("endCursor")
        except Exception as exc:
            logger.warning("Post backfill from GraphQL failed", network=self.network, error=str(exc))
            return
        logger.info("Post backfill from GraphQL done", network=self.network, events=seen)

    async def run_forever(self) -> None:
        await self._backfill_posts_from_graphql()
        start = await self._resolve_start_checkpoint()
        logger.info(
            "Starting gRPC sync",
            network=self.network,
            stream_id=self.checkpoint_stream_id,
            package_id=self.stream_id,
            sync_mode=self.sync_mode,
            start_checkpoint=start,
            mock_mode=self.profile.grpc_sync.mock_mode,
        )
        while True:
            try:
                async for event in self.client.stream_events(start_checkpoint=start):
                    if event.event_type == CHECKPOINT_MARKER_EVENT:
                        if self._should_save_checkpoint():
                            await self._save_checkpoint(event.checkpoint_sequence, None)
                        start = event.checkpoint_sequence
                        continue
                    self._events_since_save = True
                    await self._handle_event(event)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("gRPC sync error", network=self.network, error=str(exc))
                await event_bus.publish(
                    "sync.error",
                    {
                        "network": self.network,
                        "stream_id": self.checkpoint_stream_id,
                        "package_id": self.stream_id,
                        "error": str(exc),
                    },
                )
                await asyncio.sleep(self.profile.grpc_sync.poll_interval_seconds)

    async def _handle_event(self, event) -> None:
        if event.event_type == "PoCDisputeResolvedEvent":
            post_id = str((event.payload or {}).get("post_id") or "")
            if post_id:
                released = self.jobs.release_dispute_deferred(self.network, post_id)
                logger.info(
                    "Released composition jobs after PoC dispute resolved",
                    network=self.network,
                    post_id=post_id,
                    released=released,
                )
            return
        if event.event_type == "MediaResolutionRequestedEvent":
            await self._handle_media_resolution_requested(event)
            return
        if event.event_type == "DerivativeAssetFinalizedEvent":
            await self._handle_derivative_asset_finalized(event)
            return
        if event.event_type == "OriginalAssetFinalizedEvent":
            await self._handle_original_asset_finalized(event)
            return
        if event.event_type in {
            "ResolvedPolicyUpdatedEvent",
            "EmbeddedBindingRecordedEvent",
            "UsageDecisionRefreshedEvent",
            "ContainerUsageDeniedEvent",
        }:
            await self._handle_enforcement_or_policy_event(event)
            return
        if event.event_type != "PostCreatedEvent":
            return
        await self._handle_post_created(event)

    async def _handle_derivative_asset_finalized(self, event) -> None:
        payload = dict(event.payload or {})
        pending_id = str(payload.get("pending_id") or "")
        child_asset_id = str(payload.get("child_asset_id") or "")
        if not child_asset_id:
            return
        if pending_id:
            self.pending_assets.upsert(
                self.network,
                {
                    "pending_id": pending_id,
                    "status": "finalized",
                    "child_asset_id": child_asset_id,
                    "finalize_tx_digest": event.transaction_digest,
                },
            )
        self.media_assets.upsert(
            self.network,
            {
                "asset_id": child_asset_id,
                "pending_id": pending_id or None,
                "originality_status": 2,
                "resolve_tx_digest": event.transaction_digest,
            },
        )
        for edge in payload.get("finalized_edges") or []:
            if not isinstance(edge, dict):
                continue
            parent_id = edge.get("parent_asset_id")
            if parent_id:
                self.derivative_edges.record(
                    self.network,
                    {
                        "parent_asset_id": str(parent_id),
                        "child_asset_id": child_asset_id,
                        "relationship_type": int(edge.get("relationship_type") or 1),
                        "license_instance_id": edge.get("license_instance_id"),
                        "template_version_id": edge.get("template_version_id"),
                        "parent_share_bps": edge.get("parent_share_bps"),
                        "tx_digest": event.transaction_digest,
                    },
                )

    async def _handle_original_asset_finalized(self, event) -> None:
        payload = dict(event.payload or {})
        pending_id = str(payload.get("pending_id") or "")
        child_asset_id = str(payload.get("child_asset_id") or "")
        if not child_asset_id:
            return
        if pending_id:
            self.pending_assets.upsert(
                self.network,
                {
                    "pending_id": pending_id,
                    "status": "finalized",
                    "child_asset_id": child_asset_id,
                    "finalize_tx_digest": event.transaction_digest,
                },
            )
        self.media_assets.upsert(
            self.network,
            {
                "asset_id": child_asset_id,
                "pending_id": pending_id or None,
                "originality_status": 1,
                "resolve_tx_digest": event.transaction_digest,
            },
        )
        self.jobs.enqueue(
            self.network,
            child_asset_id,
            job_type="materialize_policy",
            payload={"asset_id": child_asset_id},
        )

    async def _handle_enforcement_or_policy_event(self, event) -> None:
        payload = dict(event.payload or {})
        post_id = str(payload.get("post_id") or payload.get("container_id") or "")
        if not post_id:
            return
        snapshot = self.post_enforcement.get(self.network, post_id) or {
            "post_id": post_id,
            "bindings_json": [],
            "usage_decisions_json": [],
            "usage_denials_json": [],
            "playback_policy_json": {},
        }
        if event.event_type == "EmbeddedBindingRecordedEvent":
            bindings = list(snapshot.get("bindings_json") or [])
            bindings.append(payload)
            snapshot["bindings_json"] = bindings
        elif event.event_type == "UsageDecisionRefreshedEvent":
            decisions = list(snapshot.get("usage_decisions_json") or [])
            decisions.append(payload)
            snapshot["usage_decisions_json"] = decisions
        elif event.event_type == "ContainerUsageDeniedEvent":
            denials = list(snapshot.get("usage_denials_json") or [])
            denials.append(payload)
            snapshot["usage_denials_json"] = denials
        snapshot["tx_digest"] = event.transaction_digest
        self.post_enforcement.upsert(self.network, snapshot)

    async def _handle_media_resolution_requested(self, event) -> None:
        payload = dict(event.payload or {})
        request_id = payload.get("request_id")
        if not request_id:
            return
        # The post worker submits this request and finalizes it itself.
        oracle = _oracle_submitter_address()
        submitter = str(payload.get("submitter") or "").strip().lower()
        if oracle and submitter and submitter.removeprefix("0x") == oracle.removeprefix("0x"):
            logger.info(
                "Skipping resolve_media_asset; oracle already finalizes its own request",
                request_id=request_id,
            )
            return
        job_id = self.jobs.enqueue(
            self.network,
            post_id=str(request_id),
            job_type="resolve_media_asset",
            payload={
                **payload,
                "tx_digest": event.transaction_digest,
                "event_sequence": getattr(event, "event_idx", 0) or 0,
            },
        )
        logger.info(
            "Enqueued resolve_media_asset job",
            network=self.network,
            request_id=request_id,
            job_id=job_id,
        )

    async def _handle_post_created(self, event) -> None:
        parsed = parse_post_created(event.payload)
        if not parsed:
            return

        media_asset_ids = parsed.get("media_asset_ids") or []
        media_urls = parsed.get("media_urls") or []
        audio_metadata = parse_post_audio_metadata(parsed.get("metadata_json"))
        enable_poc = parsed.get("enable_poc", True)
        platform_id = parsed.get("platform_id")
        metadata_json = parsed.get("metadata_json") or (event.payload or {}).get("metadata_json")
        media_types = parsed.get("media_types") or []
        plan = plan_post_media_jobs(
            media_urls=media_urls,
            media_types=media_types,
            media_asset_ids=media_asset_ids,
            metadata_json=metadata_json,
            enable_poc=bool(enable_poc),
        )

        if plan["action"] == "skip":
            return

        inserted = self.posts.upsert_discovered(
            self.network,
            parsed["post_id"],
            creator_address=parsed.get("creator"),
            enable_poc=bool(enable_poc),
            media_urls=media_urls,
            media_types=media_types,
            media_asset_ids=media_asset_ids,
            composition_status=parsed.get("composition_status"),
            monetization_status=parsed.get("monetization_status"),
            platform_id=platform_id,
            metadata={
                "tx_digest": event.transaction_digest,
                "event_sequence": getattr(event, "event_idx", 0) or 0,
                "spt_id": parsed.get("spt_id"),
                "platform_id": platform_id,
                **audio_metadata,
            },
        )
        if not inserted:
            return

        await event_bus.publish(
            "post.discovered",
            {
                "network": self.network,
                "post_id": parsed["post_id"],
                "media_urls": media_urls,
                "media_asset_ids": media_asset_ids,
                "platform_id": platform_id,
                "enable_poc": bool(enable_poc),
            },
        )

        if plan["action"] == "analyze_composition":
            job_id = self.jobs.enqueue(
                self.network,
                parsed["post_id"],
                job_type="analyze_composition",
                payload={
                    "media_asset_ids": plan["media_asset_ids"],
                    "parent_post_id": parsed.get("parent_post_id"),
                    "spt_id": parsed.get("spt_id"),
                    "tx_digest": event.transaction_digest,
                    "platform_id": platform_id,
                    **audio_metadata,
                },
            )
            logger.info(
                "Enqueued analyze_composition job",
                network=self.network,
                post_id=parsed["post_id"],
                job_id=job_id,
                asset_count=len(plan["media_asset_ids"]),
            )
            return

        if plan["action"] == "resolve_post_media":
            clips = plan["clips"]
            first = clips[0]
            job_id = self.jobs.enqueue(
                self.network,
                parsed["post_id"],
                job_type="resolve_post_media",
                payload={
                    "post_id": parsed["post_id"],
                    "clips": clips,
                    "existing_media_asset_ids": plan["existing_media_asset_ids"],
                    "content_commitment": first.get("content_commitment"),
                    "observed_fingerprint_commitment": first.get("observed_fingerprint_commitment"),
                    "media_type": first.get("media_type"),
                    "submitter": parsed.get("creator") or parsed.get("owner") or "",
                    "media_urls": media_urls,
                    "storage_asset_id": first.get("storage_asset_id") or "",
                    "parent_post_id": parsed.get("parent_post_id"),
                    "spt_id": parsed.get("spt_id"),
                    "tx_digest": event.transaction_digest,
                    "platform_id": platform_id,
                    "usage_rights": parse_post_usage_rights(metadata_json),
                    **audio_metadata,
                },
            )
            logger.info(
                "Enqueued resolve_post_media job",
                network=self.network,
                post_id=parsed["post_id"],
                job_id=job_id,
                clip_count=len(clips),
            )
            return

        for idx, url in enumerate(media_urls):
            media_type = infer_media_type(url, idx, media_types)
            job_id = self.jobs.enqueue(
                self.network,
                parsed["post_id"],
                job_type="analyze_post",
                media_url=url,
                media_index=idx,
                media_type=media_type,
                payload={"platform_id": platform_id},
            )
            logger.info(
                "Enqueued analyze job",
                network=self.network,
                post_id=parsed["post_id"],
                job_id=job_id,
                media_url=url,
            )


async def run_sync_for_network(network: str) -> None:
    service = GrpcSyncService(network)
    await service.run_forever()
