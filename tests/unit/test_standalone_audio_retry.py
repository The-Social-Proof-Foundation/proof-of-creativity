"""A song whose file isn't ready yet is retried; other failures are not."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.services.analysis.media_fetcher import MediaNotReadyError
from app.workers import oracle_worker as ow


def _job(attempts: int = 1) -> dict:
    return {
        "attempts": attempts,
        "payload": {
            "request_id": "0x1",
            "observed_fingerprint_commitment": "aa",
            "content_commitment": "bb",
            "media_type": 3,
            "submitter": "0x2",
        },
    }


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://backend.example/source-access")
    return httpx.HTTPStatusError("error", request=request, response=httpx.Response(status, request=request))


async def _resolve(error: Exception, attempts: int = 1) -> None:
    worker = ow.OracleWorker.__new__(ow.OracleWorker)
    with patch.object(ow, "fetch_audio_source", AsyncMock(side_effect=error)):
        await worker._process_resolve_media_asset(_job(attempts))


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [_http_error(425), _http_error(503), MediaNotReadyError("audio-source-lease")])
async def test_not_ready_song_is_requeued(error):
    with pytest.raises(ow.RequeueJob) as raised:
        await _resolve(error)
    assert raised.value.delay_seconds == 15
    assert raised.value.payload["request_id"] == "0x1"


@pytest.mark.asyncio
async def test_retry_waits_longer_each_time():
    with pytest.raises(ow.RequeueJob) as raised:
        await _resolve(_http_error(425), attempts=4)
    assert raised.value.delay_seconds == 120


@pytest.mark.asyncio
async def test_refused_song_is_not_requeued():
    with pytest.raises(httpx.HTTPStatusError):
        await _resolve(_http_error(403))


@pytest.mark.asyncio
async def test_song_is_requeued_when_the_signature_check_is_down():
    worker = ow.OracleWorker.__new__(ow.OracleWorker)
    worker._finalize_media_resolution = AsyncMock(side_effect=ow.SignatureCheckUnavailable("down"))
    analysis = SimpleNamespace(media_id="m", match_scores=[])
    with (
        patch.object(ow, "fetch_audio_source", AsyncMock(return_value={"sourceUrl": "https://x.example/a"})),
        patch.object(ow, "fetch_and_analyze_standalone_audio", AsyncMock(return_value=analysis)),
        pytest.raises(ow.RequeueJob) as raised,
    ):
        await worker._process_resolve_media_asset(_job())
    assert raised.value.delay_seconds == 30
