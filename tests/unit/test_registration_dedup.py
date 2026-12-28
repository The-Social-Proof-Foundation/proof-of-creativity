"""Registration decides lineage automatically; composition pays the parent from on-chain config."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.models.similarity import MediaMatch
from app.services.composition_submission import AssetVersionInput, build_revenue_manifest
from app.services.decision_engine import redirect_share_bps
from app.services.media_asset_submission import (
    ORIGINALITY_DERIVATIVE,
    ORIGINALITY_ORIGINAL,
    verified_visual_registration_rights,
)
from app.services.myso_client import _normalize_object_id as norm
from app.services.poc_utils import OFFCHAIN_DEFAULT_POC_CONFIG
from app.workers import oracle_worker as ow
from tests.unit.test_post_first_ptb import (
    ARG_BENEFICIARIES,
    ARG_SHARE_BPS,
    ARG_SOURCES,
    ORIGINAL,
    OTHER,
    OWNER,
    SOUNDTRACK,
    VIDEO,
    _analysis,
    _job,
    _run,
    _soundtrack_row,
    make_worker,
    poc_env,  # noqa: F401
)


def _match(media_id: str, score: float) -> MediaMatch:
    return MediaMatch(
        media_id=media_id,
        similarity_score=score,
        match_type="embedding",
        confidence_level="high",
    )


def _original_row(asset_id: str = ORIGINAL, corpus: str = "corpus-orig", registered_at: str = "2026-01-01") -> dict:
    return {
        "asset_id": asset_id,
        "media_type": 2,
        "creators": [OTHER],
        "corpus_media_id": corpus,
        "registered_at": registered_at,
        "originality_status": ORIGINALITY_ORIGINAL,
        "rights_json": {},
    }


def _finalize_resolution(worker):
    return worker.submitter.submit_finalize_media_asset.call_args.args[0]


async def _register(worker, **payload_extra):
    payload = {"post_id": "0xpost", "url": "https://cdn/v.mp4", **payload_extra}
    with patch.object(ow.event_bus, "publish", new_callable=AsyncMock):
        return await worker._finalize_media_resolution(
            request_id="0xreq",
            fp_hex="bb" * 16,
            content_hex="aa" * 16,
            media_type=2,
            submitter=OWNER,
            payload=payload,
        )


@pytest.mark.asyncio
async def test_exact_fingerprint_links_existing_without_similarity_search():
    rights = verified_visual_registration_rights(
        submitter=OTHER, content_commitment_hex="cc" * 16, fingerprint_commitment_hex="bb" * 16
    )
    rows = {ORIGINAL: {**_original_row(), "rights_json": rights}}
    worker = make_worker(rows)
    worker.fingerprint_obs.find_asset_for_fingerprint.return_value = ORIGINAL
    await _register(worker)
    worker.analysis.analyze.assert_not_called()
    args = _finalize_resolution(worker)["arguments"]
    assert args[2] == [ORIGINAL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "score,expect_parent",
    [(0.96, True), (0.94, False)],
)
async def test_similarity_threshold_decides_derivative(score, expect_parent):
    rows = {ORIGINAL: _original_row()}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("corpus-orig", score)]))
    new_id = await _register(worker)
    record = rows[new_id]
    assert record["corpus_media_id"] == "corpus-new"
    if expect_parent:
        assert record["originality_status"] == ORIGINALITY_DERIVATIVE
        assert record["lineage_parent_id"] == ORIGINAL
    else:
        assert record["originality_status"] == ORIGINALITY_ORIGINAL
        assert record["lineage_parent_id"] is None


@pytest.mark.asyncio
async def test_match_without_registered_asset_registers_original():
    worker = make_worker({}, analysis=_analysis(matches=[_match("off-network-corpus", 0.99)]))
    new_id = await _register(worker)
    worker.media_assets.find_by_corpus_media_id.assert_called()
    assert worker.media_assets.upsert.call_args.args[1]["asset_id"] == new_id
    assert worker.media_assets.upsert.call_args.args[1]["lineage_parent_id"] is None


@pytest.mark.asyncio
async def test_same_wallet_earlier_work_is_the_lineage_parent():
    rows = {ORIGINAL: {**_original_row(), "creators": [OWNER]}}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("corpus-orig", 0.99)]))
    new_id = await _register(worker)
    assert rows[new_id]["originality_status"] == ORIGINALITY_DERIVATIVE
    assert rows[new_id]["lineage_parent_id"] == ORIGINAL


@pytest.mark.asyncio
async def test_registration_does_not_parent_its_own_corpus_id():
    rows = {ORIGINAL: {**_original_row(corpus="corpus-new"), "creators": [OWNER]}}
    worker = make_worker(
        rows,
        analysis=_analysis(media_id="corpus-new", matches=[_match("corpus-new", 1.0), _match("missing", 0.99)]),
    )
    new_id = await _register(worker)
    assert rows[new_id]["lineage_parent_id"] is None


@pytest.mark.asyncio
async def test_quote_repost_prefers_parent_post_asset_then_earliest():
    early = _original_row("0x7001", "corpus-early", "2025-01-01")
    on_parent = _original_row("0x7002", "corpus-parent", "2026-06-01")
    later = _original_row("0x7003", "corpus-later", "2026-07-01")
    rows = {r["asset_id"]: r for r in (early, on_parent, later)}
    matches = [_match("corpus-early", 0.97), _match("corpus-parent", 0.96), _match("corpus-later", 0.99)]
    worker = make_worker(rows, analysis=_analysis(matches=matches))
    worker.posts.get.side_effect = lambda _net, pid: (
        {"media_asset_ids": ["0x7002"]} if pid == "0xparentpost" else {"post_id": pid, "creator_address": OWNER}
    )
    new_id = await _register(worker, parent_post_id="0xparentpost")
    assert rows[new_id]["lineage_parent_id"] == "0x7002"

    worker2 = make_worker(dict(rows), analysis=_analysis(matches=[_match("corpus-later", 0.99), _match("corpus-early", 0.97)]))
    new_id2 = await _register(worker2)
    assert worker2.media_assets.upsert.call_args.args[1]["lineage_parent_id"] == "0x7001"


@pytest.mark.asyncio
async def test_composition_redirects_to_lineage_parent_with_owner_remainder():
    rows = {SOUNDTRACK: _soundtrack_row(), ORIGINAL: _original_row()}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("corpus-orig", 0.97)]))
    await _run(worker, _job())
    calls = worker.submitter.submit_move_call_batch.call_args.args[0]
    analyze = next(call for call in calls if call["function"] == "analyze_post_composition_from_parts")
    args = analyze["arguments"]
    assert args[ARG_BENEFICIARIES] == [norm(OTHER), norm(OWNER)]
    # revenue_redirect_percentage 100 → 10_000, capped to max_embedded_asset_redirect_bps 5_000.
    assert args[ARG_SHARE_BPS] == ["5000", "5000"]
    assert args[ARG_SOURCES] == [[norm(VIDEO)], []]


def test_share_license_compensation_wins():
    assert redirect_share_bps(dict(OFFCHAIN_DEFAULT_POC_CONFIG), license_compensation_bps=1200) == 1200


def test_share_embedded_audio_only_uses_embedded_bps():
    cfg = {**OFFCHAIN_DEFAULT_POC_CONFIG, "video_embedded_audio_redirect_bps": 3000}
    assert redirect_share_bps(cfg, embedded_audio_only=True) == 3000


def test_share_defaults_to_revenue_redirect_percentage():
    cfg = {**OFFCHAIN_DEFAULT_POC_CONFIG, "revenue_redirect_percentage": 40}
    assert redirect_share_bps(cfg) == 4000


def test_manifest_caps_source_share_and_owner_takes_rest():
    entry = AssetVersionInput(asset_id=VIDEO, share_bps=10_000, beneficiary=OTHER, source_asset_id=VIDEO)
    manifest = build_revenue_manifest([entry], max_embedded_asset_redirect_bps=5000, owner=OWNER)
    assert [(e["beneficiary"], e["share_bps"]) for e in manifest["entries"]] == [
        (norm(OTHER), "5000"),
        (norm(OWNER), "5000"),
    ]
    assert manifest["entries"][1]["source_asset_id"] == []


ANCHOR = "0x" + "a1" * 32
UNCLAIMED = "0x" + "cd" * 32  # the oracle wallet


def _resolved(asset_id: str) -> dict:
    return {
        "tx_hash": "0xfinalize",
        "events": [{"type": "::MediaAssetResolvedEvent", "parsedJson": {"fields": {"media_asset_id": asset_id}}}],
    }


@pytest.mark.asyncio
async def test_seeded_work_is_registered_first_and_the_upload_becomes_its_derivative(monkeypatch):
    monkeypatch.setattr(ow.asyncio, "sleep", AsyncMock())
    rows: dict[str, dict] = {}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("disc-seed", 0.99)]))
    worker.submitter.client = SimpleNamespace(wallet=SimpleNamespace(get_address=lambda: UNCLAIMED))
    worker.provenance.get_embedding_provenance.side_effect = lambda mid: (
        {"corpus_scope": "discovered", "discovery_asset_id": "d1"} if mid == "disc-seed" else None
    )
    worker.discovery.match_rights.return_value = {
        "discovery_asset_id": "d1",
        "media_type": "image",
        "corpus_media_id": "disc-seed",
        "seed": True,
        "creator_approved": False,
        "license": "cc0",
        "external_source_url": "https://commons/x.jpg",
        "canonical_metadata": {"source_page_url": "https://commons/File:X"},
    }
    worker.submitter.submit_finalize_media_asset.side_effect = [_resolved(ANCHOR), _resolved(VIDEO)]
    worker._copied_work_grants = lambda parent, submitter: rows[parent]["rights_json"]["usage_grants"]

    new_id = await _register(worker)

    anchor = rows[ANCHOR]
    assert anchor["corpus_media_id"] == "disc-seed"
    assert anchor["originality_status"] == ORIGINALITY_ORIGINAL
    assert [norm(c) for c in anchor["creators"]] == [norm(UNCLAIMED)]
    upload = rows[new_id]
    assert upload["originality_status"] == ORIGINALITY_DERIVATIVE
    assert upload["lineage_parent_id"] == ANCHOR


@pytest.mark.asyncio
async def test_an_existing_anchor_is_reused():
    rows = {ANCHOR: {**_original_row(ANCHOR, corpus="disc-seed"), "creators": [UNCLAIMED]}}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("disc-seed", 0.99)]))
    new_id = await _register(worker)
    assert rows[new_id]["lineage_parent_id"] == ANCHOR
    worker.provenance.get_embedding_provenance.assert_not_called()


@pytest.mark.asyncio
async def test_anchor_job_registers_an_open_seed_work(monkeypatch):
    monkeypatch.setattr(ow.asyncio, "sleep", AsyncMock())
    rows: dict[str, dict] = {}
    worker = make_worker(rows)
    worker.submitter.client = SimpleNamespace(wallet=SimpleNamespace(get_address=lambda: UNCLAIMED))
    worker.discovery.match_rights.return_value = {
        "discovery_asset_id": "d2",
        "seed": True,
        "creator_approved": False,
        "rights_class": "open",
        "license": "by",
        "media_type": "video",
        "corpus_media_id": "disc-film",
        "external_source_url": "https://archive.org/download/x/x.mp4",
        "canonical_metadata": {},
    }
    worker.submitter.submit_finalize_media_asset.return_value = _resolved(ANCHOR)
    with patch.object(ow.event_bus, "publish", new_callable=AsyncMock):
        result = await worker._process_anchor_seed_asset({"payload": {"discovery_asset_id": "d2"}})
    assert result == {"asset_id": ANCHOR}
    assert rows[ANCHOR]["corpus_media_id"] == "disc-film"
    assert rows[ANCHOR]["metadata"] == {"seed_anchor": "d2"}


@pytest.mark.asyncio
async def test_anchor_job_refuses_works_that_are_not_open():
    worker = make_worker({})
    worker.discovery.match_rights.return_value = {"rights_class": "fingerprint_only", "corpus_media_id": "c"}
    with pytest.raises(ValueError, match="not a fingerprinted open-license work"):
        await worker._process_anchor_seed_asset({"payload": {"discovery_asset_id": "d3"}})
