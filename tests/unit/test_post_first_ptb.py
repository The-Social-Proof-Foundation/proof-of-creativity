"""Post-first composition: attach + analyze go out as one transaction that matches the post.

The Move calls are built by the real builders; only the RPC transport is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.chain.move_address import bytes_to_move_hex
from app.services.analysis.pipeline import AnalysisResult
from app.services.myso_client import _normalize_object_id as norm
from app.services.poc_utils import OFFCHAIN_DEFAULT_POC_CONFIG
from app.services.post_enforcement_submission import audio_edit_recipe_commitment
from app.workers import oracle_worker as ow

OWNER = "0xowner"
OTHER = "0xother"
SOUNDTRACK = "0x5001"
VIDEO = "0x5002"
ORIGINAL = "0x5003"
RECIPE = {"track": "song", "start_ms": 0, "end_ms": 15000}

# analyze_post_composition_from_parts argument positions
ARG_ASSET_IDS = 8
ARG_USAGE_CLASSES = 12
ARG_BENEFICIARIES = 13
ARG_SHARE_BPS = 14
ARG_SOURCES = 15
ARG_UNRESOLVED = 20


@pytest.fixture(autouse=True)
def poc_env(monkeypatch):
    monkeypatch.setenv("MYSO_POC_PACKAGE_ID", "0xpackage")
    monkeypatch.setenv("MYSO_POC_CONFIG_ID", "0xconfig")
    monkeypatch.setenv("MYSO_POC_REGISTRY_ID", "0xregistry")
    monkeypatch.setenv("MYSO_POC_VAULT_DIRECTORY_ID", "0xvault")
    monkeypatch.setenv("MYSO_POC_ORACLE_ADDRESS", "0xoracle")
    monkeypatch.delenv("MYSO_TOKEN_REGISTRY_ID", raising=False)


def _analysis(media_id: str = "corpus-new", matches=None, sounds=None) -> AnalysisResult:
    return AnalysisResult(
        network="localnet",
        post_id="0xpost",
        media_url="https://cdn/v.mp4",
        media_index=0,
        media_type=2,
        media_id=media_id,
        matches=matches or [],
        sounds=sounds or [],
    )


def make_worker(rows: dict[str, dict], *, analysis: AnalysisResult | None = None, batch_result=None):
    worker = ow.OracleWorker.__new__(ow.OracleWorker)
    worker.network = "localnet"
    worker.submitter = MagicMock()
    worker.submitter.client = None
    worker.submitter.get_poc_config.return_value = dict(OFFCHAIN_DEFAULT_POC_CONFIG)
    worker.submitter.submit_move_call.return_value = {
        "tx_hash": "0xsubmit",
        "events": [
            {"type": "::MediaResolutionRequestedEvent", "parsedJson": {"fields": {"request_id": "0xreq"}}}
        ],
    }
    worker.submitter.submit_finalize_media_asset.return_value = {
        "tx_hash": "0xfinalize",
        "events": [
            {"type": "::MediaAssetResolvedEvent", "parsedJson": {"fields": {"media_asset_id": VIDEO}}}
        ],
    }
    worker.submitter.submit_move_call_batch.return_value = batch_result or {
        "tx_hash": "0xbatch",
        "status": {"status": "success"},
        "events": [],
    }
    worker.jobs = MagicMock()
    worker.posts = MagicMock()
    worker.posts.get.return_value = {"post_id": "0xpost", "creator_address": OWNER}
    worker.config_cache = MagicMock()
    worker.config_cache.get.return_value = None
    worker.media_assets = MagicMock()
    worker.media_assets.get.side_effect = lambda _net, asset_id: rows.get(asset_id)
    worker.media_assets.upsert.side_effect = lambda _net, record: rows.__setitem__(record["asset_id"], record)
    worker.media_assets.find_by_fingerprint.return_value = None
    worker.media_assets.find_by_corpus_media_id.side_effect = lambda _net, mid: next(
        (r for r in rows.values() if r.get("corpus_media_id") == mid), None
    )
    worker.fingerprint_obs = MagicMock()
    worker.fingerprint_obs.find_asset_for_fingerprint.return_value = None
    worker.provenance = MagicMock()
    worker.provenance.get_embedding_provenance.return_value = None
    worker.discovery = MagicMock()
    worker.asset_usages = MagicMock()
    worker.composition_records = MagicMock()
    worker.analysis = MagicMock()
    worker.analysis.analyze = AsyncMock(return_value=analysis or _analysis())
    return worker


def _soundtrack_row() -> dict:
    return {"asset_id": SOUNDTRACK, "media_type": 3, "creators": [OTHER], "rights_json": {}}


def _job(**payload_extra) -> dict:
    payload = {
        "post_id": "0xpost",
        "submitter": OWNER,
        "existing_media_asset_ids": [SOUNDTRACK],
        "clips": [
            {
                "url": "https://cdn/v.mp4",
                "content_commitment": "aa" * 16,
                "observed_fingerprint_commitment": "bb" * 16,
                "media_type": 2,
            }
        ],
        "audio_edit_recipe": RECIPE,
        "media_asset_roles": {SOUNDTRACK: "soundtrack"},
    }
    payload.update(payload_extra)
    return {"id": "job-1", "post_id": "0xpost", "payload": payload}


async def _run(worker, job):
    with patch.object(ow.event_bus, "publish", new_callable=AsyncMock):
        await worker._process_resolve_post_media(job)


@pytest.mark.asyncio
async def test_attach_and_analyze_one_batch_matching_post_list():
    rows = {SOUNDTRACK: _soundtrack_row()}
    worker = make_worker(rows)
    await _run(worker, _job())

    worker.jobs.enqueue.assert_called_once()
    assert worker.jobs.enqueue.call_args.kwargs["job_type"] == "refresh_post_usage_decisions"

    calls = worker.submitter.submit_move_call_batch.call_args.args[0]
    assert [c["function"] for c in calls] == [
        "attach_resolved_media_assets",
        "analyze_post_composition_from_parts",
        "record_embedded_bindings_from_parts",
    ]
    attach, analyze, bindings_call = calls
    assert attach["arguments"][2] == [norm(VIDEO)]
    # The post after attach is [soundtrack, video]; the analysis must list exactly that, in order.
    assert analyze["arguments"][ARG_ASSET_IDS] == [norm(SOUNDTRACK), norm(VIDEO)]
    assert analyze["arguments"][ARG_USAGE_CLASSES] == [5, 1]
    assert analyze["arguments"][ARG_UNRESOLVED] is False
    assert all(not isinstance(a, dict) for a in analyze["arguments"])

    sources = bindings_call["arguments"][3]
    evidence = bindings_call["arguments"][7]
    expected = bytes_to_move_hex(audio_edit_recipe_commitment(RECIPE))
    by_source = dict(zip(sources, evidence))
    assert by_source[norm(SOUNDTRACK)] == [expected]
    assert by_source[norm(VIDEO)] == []


@pytest.mark.asyncio
async def test_derivative_batch_includes_bindings_and_manifest():
    rows = {
        VIDEO: {
            "asset_id": VIDEO,
            "media_type": 2,
            "originality_status": 2,
            "lineage_parent_id": ORIGINAL,
            "creators": [OTHER],
            "beneficiaries": [OTHER],
            "rights_json": {},
        },
        ORIGINAL: {
            "asset_id": ORIGINAL,
            "media_type": 2,
            "creators": [OTHER],
            "beneficiaries": [OTHER],
            "rights_json": {},
        },
    }
    worker = make_worker(rows)
    job = _job()
    job["payload"]["clips"] = [{"media_asset_id": VIDEO, "url": "https://cdn/v.mp4", "media_type": 2}]
    job["payload"]["existing_media_asset_ids"] = []
    job["payload"]["media_asset_roles"] = {}
    job["payload"].pop("audio_edit_recipe", None)
    await _run(worker, job)
    calls = worker.submitter.submit_move_call_batch.call_args.args[0]
    assert [c["function"] for c in calls] == [
        "attach_resolved_media_assets",
        "analyze_post_composition_from_parts",
        "record_embedded_bindings_from_parts",
        "submit_candidate_revenue_manifest_from_parts",
    ]
    manifest = calls[-1]["arguments"]
    assert sum(int(bps) for bps in manifest[3]) == 10_000


@pytest.mark.asyncio
async def test_soundtrack_without_recipe_fails_instead_of_dropping_evidence():
    rows = {SOUNDTRACK: _soundtrack_row()}
    worker = make_worker(rows)
    with pytest.raises(ValueError, match="audio_edit_recipe"):
        await _run(worker, _job(audio_edit_recipe=None))
    worker.submitter.submit_move_call_batch.assert_not_called()


@pytest.mark.asyncio
async def test_asset_missing_from_oracle_store_is_read_from_chain_not_skipped():
    rows: dict[str, dict] = {}
    worker = make_worker(rows)
    client = MagicMock()
    chain_objects = {
        "0xpost": {"media_asset_ids": [SOUNDTRACK]},
        SOUNDTRACK: {
            "media_type": 3,
            "rights_version": "4",
            "economics_version": "2",
            "authorization_version": "3",
            "originality_status": 1,
            "lineage_parent_id": None,
            "creators": [OTHER],
        },
    }
    client.fetch_post_fields.side_effect = lambda oid: (chain_objects.get(oid, {}), None)
    client.extract_spt_pool_id.return_value = None
    client.wallet.get_address.return_value = "0xoracle"
    worker.submitter.client = client
    await _run(worker, _job())

    analyze = next(
        c
        for c in worker.submitter.submit_move_call_batch.call_args.args[0]
        if c["function"] == "analyze_post_composition_from_parts"
    )
    assert analyze["arguments"][ARG_ASSET_IDS] == [norm(SOUNDTRACK), norm(VIDEO)]
    assert analyze["arguments"][9][0] == "4"
    assert analyze["arguments"][11][0] == "3"


@pytest.mark.asyncio
async def test_clip_not_ready_composes_partial_and_requeues():
    rows = {SOUNDTRACK: _soundtrack_row()}
    worker = make_worker(rows)
    worker.analysis.analyze = AsyncMock(side_effect=ow.MediaNotReadyError("hls", message="not ready"))
    with pytest.raises(ow.RequeueJob) as excinfo:
        await _run(worker, _job())

    calls = worker.submitter.submit_move_call_batch.call_args.args[0]
    assert [c["function"] for c in calls] == [
        "analyze_post_composition_from_parts",
        "record_embedded_bindings_from_parts",
    ]
    assert calls[0]["arguments"][ARG_ASSET_IDS] == [norm(SOUNDTRACK)]
    assert calls[0]["arguments"][ARG_UNRESOLVED] is True
    # composition_status: pending ("review pending"), not invalid.
    assert calls[0]["arguments"][4] == 1
    # The retry reuses the resolution request instead of opening another.
    assert excinfo.value.payload["clips"][0]["request_id"] == "0xreq"


@pytest.mark.asyncio
async def test_dispute_abort_defers_with_resolved_clip_ids():
    rows = {SOUNDTRACK: _soundtrack_row()}
    abort = (
        'MoveAbort(MoveLocation { module: ModuleId { address: 0x50c1, name: Identifier("proof_of_creativity") }, '
        'function: 12, instruction: 40, function_name: Some("run_analyze_post_composition") }, 34) in command 1'
    )
    worker = make_worker(
        rows,
        batch_result={"tx_hash": "0xbatch", "status": {"status": "failure", "error": abort}, "events": []},
    )
    with pytest.raises(ow.CompositionDeferredForDispute) as excinfo:
        await _run(worker, _job())
    assert excinfo.value.payload["clips"][0]["media_asset_id"] == VIDEO
    worker.composition_records.insert.assert_not_called()


@pytest.mark.asyncio
async def test_other_chain_failure_raises():
    rows = {SOUNDTRACK: _soundtrack_row()}
    worker = make_worker(
        rows,
        batch_result={"tx_hash": "0xbatch", "status": {"status": "failure", "error": "InsufficientGas"}, "events": []},
    )
    with pytest.raises(RuntimeError, match="InsufficientGas"):
        await _run(worker, _job())
