"""Seed registry: ramp, query rotation, duplicate links, anchors and who a seeded work pays."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.discovery.embedding_service import earlier_copy
from app.discovery.scheduler import DiscoveryScheduler
from app.discovery.seed_ramp import SeedRampSettings, SeedRampSnapshot, is_holding, ramp_cap, seed_allowance
from app.discovery.sources import open_media
from app.discovery.sources.config_loader import SourceConfig
from app.services.analysis.pipeline import payable_identity
from app.services.media_asset_submission import (
    CLAIM_TYPE_AUTHORSHIP,
    DEFAULT_VISUAL_USAGES,
    USAGE_SOCIAL_POST,
    seed_anchor_commitments,
    seed_anchor_rights,
)

NOW = datetime(2026, 12, 28, tzinfo=timezone.utc)
SETTINGS = SeedRampSettings(start=500, per_day=2000, total_target=20000, max_failure_rate=0.25)
CLAIMANT = "0x" + "ab" * 32
ORACLE = "0x" + "cd" * 32


def _snapshot(admitted=0, first=None, recent=0, failed=0):
    return SeedRampSnapshot(admitted=admitted, first_admitted_at=first, recent_jobs=recent, recent_failed=failed)


# --- Ramp ------------------------------------------------------------------------------------


def test_ramp_starts_small_then_grows_daily_up_to_the_target():
    assert ramp_cap(SETTINGS, None, NOW) == 500
    assert ramp_cap(SETTINGS, NOW - timedelta(hours=23), NOW) == 500
    assert ramp_cap(SETTINGS, NOW - timedelta(days=1), NOW) == 2500
    assert ramp_cap(SETTINGS, NOW - timedelta(days=30), NOW) == 20000


def test_allowance_is_what_the_cap_leaves():
    assert seed_allowance(SETTINGS, _snapshot(), NOW) == 500
    assert seed_allowance(SETTINGS, _snapshot(admitted=480, first=NOW), NOW) == 20
    assert seed_allowance(SETTINGS, _snapshot(admitted=900, first=NOW), NOW) == 0


def test_ramp_holds_on_a_high_failure_rate_once_there_are_enough_jobs():
    assert not is_holding(SETTINGS, _snapshot(recent=10, failed=9))
    assert is_holding(SETTINGS, _snapshot(recent=100, failed=30))
    assert not is_holding(SETTINGS, _snapshot(recent=100, failed=20))
    assert seed_allowance(SETTINGS, _snapshot(first=NOW, recent=100, failed=30), NOW) == 0


def test_a_paused_import_admits_nothing():
    paused = SeedRampSettings(start=500, per_day=2000, total_target=20000, max_failure_rate=0.25, paused=True)
    assert seed_allowance(paused, _snapshot(), NOW) == 0
    assert SeedRampSettings.from_row(
        {"ramp_start": 10, "ramp_per_day": 5, "total_target": 100, "max_failure_rate": 0.5, "paused": True}
    ).paused


# --- Sources ---------------------------------------------------------------------------------


def test_queries_rotate_one_per_poll_cycle():
    cfg = {"queries": ["a", "b", "c"], "poll_every_hours": 24}
    day = 24 * 3600
    picks = [open_media.rotating_choice(cfg, "queries", "query", "", now=d * day) for d in range(4)]
    assert picks == ["a", "b", "c", "a"]
    assert open_media.rotating_choice({"query": "x"}, "queries", "query", "") == "x"
    assert open_media.rotating_choice({}, "categories", "category", "Featured") == "Featured"


def test_openverse_keeps_listed_pages_when_paging_is_cut_off():
    source = SourceConfig(id="ov", adapter_type="openverse", raw={"config": {"candidates": 60}})
    page = {"results": [{"url": f"https://a/{i}.jpg", "license": "cc0"} for i in range(20)]}
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=page) if calls["n"] == 1 else httpx.Response(401, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with patch.object(open_media, "_client", return_value=client):
        records = open_media.fetch_openverse(source)
    assert len(records) == 20


# --- Duplicates ------------------------------------------------------------------------------


def _match(score, asset_id, scope="discovered"):
    return SimpleNamespace(
        similarity_score=score,
        match_details={"corpus_scope": scope, "discovery_asset_id": asset_id},
    )


def test_earlier_copy_links_only_close_discovered_matches_of_other_assets():
    matches = [
        _match(0.99, "self"),
        _match(0.98, "other"),
        _match(0.995, "platform-row", scope="platform"),
        _match(0.90, "loose"),
    ]
    assert earlier_copy(matches, "self") == ("other", 0.98)
    assert earlier_copy([_match(0.9, "x")], "self") == (None, None)


# --- Anchors ---------------------------------------------------------------------------------


def test_open_license_anchor_is_royalty_free_irrevocable_and_credits_by_licenses():
    rights = seed_anchor_rights(claimant=CLAIMANT, license_code="by-sa", evidence={"source_url": "u"})
    assert {g["usage_class"] for g in rights["usage_grants"]} == set(DEFAULT_VISUAL_USAGES)
    assert all(g["compensation_bps"] == 0 and not g["revocable"] for g in rights["usage_grants"])
    assert all(g["attribution_required"] and g["commercial_use_permitted"] for g in rights["usage_grants"])
    cc0 = seed_anchor_rights(claimant=CLAIMANT, license_code="cc0", evidence={})
    assert not any(g["attribution_required"] for g in cc0["usage_grants"])
    authors = [c["claimant"] for c in rights["claims"] if c["claim_type"] == CLAIM_TYPE_AUTHORSHIP]
    assert authors == [CLAIMANT]


def test_restricted_license_anchor_only_allows_credited_non_commercial_posts():
    rights = seed_anchor_rights(claimant=CLAIMANT, license_code="by-nc", evidence={})
    assert [g["usage_class"] for g in rights["usage_grants"]] == [USAGE_SOCIAL_POST]
    grant = rights["usage_grants"][0]
    assert grant["attribution_required"] and not grant["commercial_use_permitted"]


def test_anchor_commitments_are_stable_per_seed_record():
    a = seed_anchor_commitments("https://x/1.jpg", "disc_1")
    assert a == seed_anchor_commitments("https://x/1.jpg", "disc_1")
    assert a != seed_anchor_commitments("https://x/2.jpg", "disc_1")
    assert all(len(c) == 32 for c in a)


def _worker():
    from app.workers.oracle_worker import OracleWorker

    worker = OracleWorker.__new__(OracleWorker)
    worker.network = "localnet"
    worker.vault_lifecycle = SimpleNamespace(
        beneficiaries=SimpleNamespace(ensure_provisioned=AsyncMock(return_value=CLAIMANT))
    )
    worker.submitter = SimpleNamespace(client=SimpleNamespace(wallet=SimpleNamespace(get_address=lambda: ORACLE)))
    return worker


def test_unapproved_seed_creator_gets_nothing_and_the_oracle_holds_the_work():
    worker = _worker()
    source = {"discovery_asset_id": "a", "creator_approved": False, "identity_hash": "h", "primary_x_handle": "ann"}
    assert asyncio.run(worker._seed_claimant(source)) == ORACLE
    worker.vault_lifecycle.beneficiaries.ensure_provisioned.assert_not_called()


def test_approved_seed_creator_is_credited_through_their_vault():
    worker = _worker()
    source = {"discovery_asset_id": "a", "creator_approved": True, "identity_hash": "h", "primary_x_handle": "ann"}
    assert asyncio.run(worker._seed_claimant(source)) == CLAIMANT


def test_anchoring_needs_the_oracle_wallet():
    worker = _worker()
    worker.submitter = SimpleNamespace(client=None)
    with pytest.raises(RuntimeError, match="oracle wallet"):
        asyncio.run(worker._seed_claimant({"discovery_asset_id": "a", "creator_approved": False}))


def test_a_match_alone_never_pays_a_seeded_works_creator():
    assert payable_identity("h", {"seed": True, "creator_approved": False}) is None
    assert payable_identity("h", {"seed": True, "creator_approved": True}) == "h"
    # Rows from curated (non-seed) sources keep their configured identity.
    assert payable_identity("h", {"seed": False, "creator_approved": False}) == "h"
    assert payable_identity("h", None) == "h"


# --- Scheduler -------------------------------------------------------------------------------


def _scheduler(repo):
    scheduler = DiscoveryScheduler.__new__(DiscoveryScheduler)
    scheduler.repo = repo
    return scheduler


def test_seed_backlog_is_admitted_within_the_allowance():
    repo = MagicMock()
    repo.seed_ramp_snapshot.return_value = _snapshot(admitted=498, first=datetime.now(timezone.utc))
    repo.seed_backlog.side_effect = lambda limit: [{"id": f"a{i}", "priority_score": 800} for i in range(limit)]
    repo.enqueue_embed_job.return_value = "job"
    assert _scheduler(repo)._admit_seed_backlog(SETTINGS) == 2
    repo.seed_backlog.assert_called_once_with(2)


def test_max_assets_caps_new_rows_per_source():
    repo = MagicMock()
    repo.source_asset_count.return_value = 5990
    capped = SourceConfig(id="s", adapter_type="openverse", raw={"config": {"max_assets": 6000}})
    uncapped = SourceConfig(id="s", adapter_type="openverse", raw={"config": {}})
    scheduler = _scheduler(repo)
    assert scheduler._room_left(capped, "pk") == 10
    assert scheduler._room_left(uncapped, "pk") is None
    # A staff override wins over the YAML cap.
    assert scheduler._room_left(capped, "pk", override=6500) == 510


# --- Creators linked by their source -----------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("https://twitter.com/AnnSmith", "annsmith"),
        ("https://x.com/@ann_smith/status/1", "ann_smith"),
        ('<a href="https://twitter.com/annsmith">Ann</a>', "annsmith"),
        ("https://twitter.com/intent/tweet?text=x", None),
        ("https://www.flickr.com/photos/ann", None),
        ("Ann Smith", None),
        (None, None),
    ],
)
def test_x_handle_comes_only_from_a_profile_link(text, expected):
    assert open_media.x_handle_from(text) == expected


def test_a_source_linked_creator_is_approved_only_when_the_source_is():
    linked = {"url": "https://a/1.jpg", "license": "cc0", "creator_url": "https://twitter.com/ann"}
    auto = SourceConfig(id="ov", adapter_type="openverse", raw={"config": {"auto_approve": True}})
    manual = SourceConfig(id="ov", adapter_type="openverse", raw={"config": {}})
    record = open_media.parse_openverse_results(auto, "images", [linked], offset=0, total=1)[0]
    assert record["creator_x_handle"] == "ann"
    assert record["creator_confidence"] >= 0.85
    assert record["approve_creator"] is True
    assert open_media.parse_openverse_results(manual, "images", [linked], offset=0, total=1)[0]["approve_creator"] is False
    unlinked = {"url": "https://a/2.jpg", "license": "cc0", "creator": "Ann"}
    record = open_media.parse_openverse_results(auto, "images", [unlinked], offset=0, total=1)[0]
    assert record["creator_x_handle"] is None and record["approve_creator"] is False


# --- Rate limits -------------------------------------------------------------------------------


def _polite(responses):
    sleeps: list[float] = []
    now = {"t": 0.0}

    def sleep(seconds):
        sleeps.append(seconds)
        now["t"] += seconds

    client = open_media.PoliteClient(sleep=sleep, clock=lambda: now["t"])
    queue = list(responses)
    client._http = httpx.Client(transport=httpx.MockTransport(lambda request: queue.pop(0)))
    return client, sleeps


def test_rate_limited_requests_wait_and_retry():
    client, sleeps = _polite([httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(200, json={})])
    assert client.get("https://commons.wikimedia.org/w/api.php").status_code == 200
    assert 7.0 in sleeps


def test_requests_to_one_host_are_paced():
    client, sleeps = _polite([httpx.Response(200, json={}), httpx.Response(200, json={})])
    client.get("https://api.openverse.org/v1/images/")
    client.get("https://api.openverse.org/v1/images/")
    assert sleeps == [open_media.HOST_MIN_INTERVAL["api.openverse.org"]]


def test_a_failed_source_is_retried_within_the_hour_not_next_cycle():
    repo = MagicMock()
    repo.seed_import_settings.return_value = {
        "paused": False, "ramp_start": 0, "ramp_per_day": 0, "total_target": 0, "max_failure_rate": 1.0,
    }
    repo.source_state.return_value = {"enabled": True, "trust_score": 0.8, "last_polled_at": None}
    repo.assets_needing_anchor.return_value = []
    repo.seed_ramp_snapshot.return_value = _snapshot()
    repo.seed_backlog.return_value = []
    scheduler = _scheduler(repo)
    scheduler._failed_at = {}
    source = SourceConfig(id="ov", adapter_type="openverse", raw={"config": {}})
    with patch("app.discovery.scheduler.load_sources_config", return_value=[source]), patch(
        "app.discovery.scheduler.discover_source", side_effect=open_media.SeedSourceUnavailable("429")
    ), patch("app.network_config.active_networks", return_value=[]):
        stats = scheduler.poll_once()
    assert stats["sources_failed"] == 1
    repo.touch_source_polled.assert_not_called()
    assert "ov" in scheduler._failed_at


# --- Short videos only -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,seconds",
    [("00:05:32", 332), ("5:32", 332), ("332", 332), ("332 seconds", 332), ("5 min", 300), (["0:45"], 45), ("", None), (None, None)],
)
def test_archive_runtime_parsing(raw, seconds):
    assert open_media.parse_runtime_seconds(raw) == seconds


def test_long_archive_videos_are_not_listed():
    source = SourceConfig(id="ia", adapter_type="internet_archive", raw={"config": {}})
    docs = [
        {"identifier": "short", "mediatype": "movies", "runtime": "0:02:10"},
        {"identifier": "long", "mediatype": "movies", "runtime": "00:10:40"},
        {"identifier": "unknown", "mediatype": "movies"},
        {"identifier": "album", "mediatype": "audio", "runtime": "45:00"},
    ]
    kept = {r["metadata"]["archive_identifier"] for r in open_media.parse_archive_docs(source, docs)}
    assert kept == {"short", "unknown", "album"}


def test_commons_videos_must_be_short_and_have_a_length():
    source = SourceConfig(id="cv", adapter_type="wikimedia_commons", raw={"config": {"max_video_seconds": 90}})
    def page(name, mime, duration=None):
        info = {"url": f"https://upload/{name}", "mime": mime}
        if duration is not None:
            info["duration"] = duration
        return {"title": f"File:{name}", "imageinfo": [info]}
    pages = {
        "1": page("short.webm", "video/webm", 42.5),
        "2": page("long.webm", "video/webm", 600),
        "3": page("unknown.webm", "video/webm"),
        "4": page("photo.jpg", "image/jpeg"),
    }
    kept = {r["title"] for r in open_media.parse_commons_pages(source, pages)}
    assert kept == {"short.webm", "photo.jpg"}


def test_archive_video_is_kept_only_when_its_file_is_short(monkeypatch):
    files = {
        "short": [{"name": "s.mp4", "format": "h.264", "length": "75.3"}],
        "long": [{"name": "l.mp4", "format": "h.264", "length": "00:10:40"}],
        "unknown": [{"name": "u.mp4", "format": "h.264"}],
    }

    class Resp:
        def __init__(self, ident):
            self.ident = ident

        def raise_for_status(self):
            return None

        def json(self):
            return {"files": files[self.ident]}

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def get(self, url):
            return Resp(url.rstrip("/").split("/")[-1])

    monkeypatch.setattr(open_media, "_client", lambda: Client())
    monkeypatch.setattr(open_media, "ARCHIVE_METADATA_URL", "https://archive.test/metadata/{identifier}")
    source = SourceConfig(id="ia", adapter_type="internet_archive", raw={"config": {"max_video_seconds": 120}})
    records = open_media.parse_archive_docs(
        source, [{"identifier": i, "mediatype": "movies"} for i in ("short", "long", "unknown")]
    )
    kept = {r["metadata"]["archive_identifier"] for r in open_media.resolve_internet_archive(records)}
    assert kept == {"short"}
