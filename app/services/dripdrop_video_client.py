"""Client for dripdrop-backend's private routes, signed by the oracle wallet."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from typing import Any
from urllib.parse import urlparse

import httpx
import structlog

from app.network_config import active_networks, load_network_profile
from app.services.myso_wallet import MySocialWallet, load_oracle_wallet
from app.services.poc_admin_auth import sign_admin_message

logger = structlog.get_logger()


def oracle_message(*, network: str, path: str, payload: str, timestamp_ms: int) -> bytes:
    return "\n".join(
        [
            "MySocial PoC oracle request",
            f"network: {network}",
            f"request: POST {path}",
            f"body-sha256: {hashlib.sha256(payload.encode('utf-8')).hexdigest()}",
            f"timestamp: {timestamp_ms}",
        ]
    ).encode("utf-8")


def _load_wallet() -> MySocialWallet | None:
    try:
        return load_oracle_wallet()
    except ValueError:
        return None


def extract_asset_id_from_hls(url: str, media_host: str) -> str | None:
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    if parsed.scheme != "https":
        return None
    host = (media_host or "").replace("https://", "").replace("http://", "").strip("/")
    if parsed.hostname != host:
        return None
    if parsed.query or parsed.fragment:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) != 2 or parts[1] != "master.m3u8":
        return None
    asset_id = parts[0]
    if not asset_id.startswith("vid_"):
        return None
    return asset_id


class DripdropVideoClient:
    def __init__(self) -> None:
        self.network = active_networks()[0]
        self.base_url = (
            os.getenv("DRIPDROP_BACKEND_URL") or load_network_profile(self.network).dripdrop_backend_url
        ).rstrip("/")
        self.media_host = (
            (os.getenv("VIDEO_MEDIA_HOST") or "media.dripdrop.social")
            .replace("https://", "")
            .replace("http://", "")
            .strip("/")
        )
        self._wallet = _load_wallet() if self.base_url else None
        self.enabled = bool(self.base_url and self._wallet)

    def is_dripdrop_hls(self, url: str) -> bool:
        return extract_asset_id_from_hls(url, self.media_host) is not None

    def _envelope(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self._wallet:
            raise RuntimeError("Dripdrop client has no oracle wallet")
        payload = json.dumps(body, separators=(",", ":"))
        timestamp_ms = int(time.time() * 1000)
        message = oracle_message(network=self.network, path=path, payload=payload, timestamp_ms=timestamp_ms)
        return {
            "payload": payload,
            "timestamp": timestamp_ms,
            "signature": sign_admin_message(self._wallet, message),
        }

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self.base_url}{path}", json=self._envelope(path, body))
            if resp.status_code >= 400:
                logger.warning("dripdrop-backend refused a request", path=path, status=resp.status_code)
            resp.raise_for_status()
            return resp.json()

    async def source_access(
        self,
        *,
        asset_id: str,
        post_object_id: str,
        creator_wallet_address: str,
        hls_url: str,
        transaction_digest: str,
        event_sequence: int,
    ) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("Dripdrop video client is not configured")
        delivery_id = f"dlv_{uuid.uuid4().hex}"
        body = {
            "deliveryId": delivery_id,
            "postObjectId": post_object_id,
            "creatorWalletAddress": creator_wallet_address,
            "hlsUrl": hls_url,
            "transactionDigest": transaction_digest,
            "eventSequence": event_sequence,
        }
        return await self._post(f"/v1/internal/video-assets/{asset_id}/source-access", body)

    async def analysis_complete(
        self,
        *,
        asset_id: str,
        post_object_id: str,
        creator_wallet_address: str,
        hls_url: str,
        transaction_digest: str,
        event_sequence: int,
        status: str,
    ) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("Dripdrop video client is not configured")
        body = {
            "postObjectId": post_object_id,
            "creatorWalletAddress": creator_wallet_address,
            "hlsUrl": hls_url,
            "transactionDigest": transaction_digest,
            "eventSequence": event_sequence,
            "status": status,
        }
        return await self._post(f"/v1/internal/video-assets/{asset_id}/analysis-complete", body)

    async def audio_source_access(
        self,
        *,
        content_commitment: str,
        resolution_request_id: str,
    ) -> dict[str, Any]:
        """Mint a short-lived private M4A lease for standalone audio resolution."""
        if not self.enabled:
            raise RuntimeError("Dripdrop source client is not configured")
        body = {
            "contentCommitment": content_commitment,
            "resolutionRequestId": resolution_request_id,
        }
        return await self._post("/v1/internal/audio-assets/source-access", body)

    async def audio_resolution_failed(self, *, resolution_request_id: str, reason: str, retryable: bool) -> None:
        body = {"resolutionRequestId": resolution_request_id, "reason": reason[:500], "retryable": retryable}
        for attempt in range(3):
            try:
                await self._post("/v1/internal/audio-assets/resolution-failed", body)
                return
            except httpx.HTTPError as exc:
                logger.warning("audio failure report not delivered", attempt=attempt + 1, error=str(exc))
                if attempt < 2:
                    await asyncio.sleep(2 * (attempt + 1))


_client: DripdropVideoClient | None = None


def get_dripdrop_video_client() -> DripdropVideoClient:
    global _client
    if _client is None:
        _client = DripdropVideoClient()
    return _client
