"""Seed corpus: open-media adapters, popularity cut, slice offsets."""

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from app.discovery.scheduler import DiscoveryScheduler
from app.discovery.slice_test import SLICE_SECONDS, slice_starts
from app.discovery.sources import open_media
from app.discovery.sources.config_loader import SourceConfig


def _source(adapter: str, **config) -> SourceConfig:
    return SourceConfig(
        id=f"test-{adapter}",
        adapter_type=adapter,
        trust_score=0.8,
        raw={"config": config},
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("cc0", "cc0"),
        ("CC0 1.0", "cc0"),
        ("Creative Commons 0", "cc0"),
        ("https://creativecommons.org/publicdomain/zero/1.0/", "cc0"),
        ("https://creativecommons.org/publicdomain/mark/1.0/", "pdm"),
        ("Public domain", "pdm"),
        ("CC BY-SA 4.0", "by-sa"),
        ("http://creativecommons.org/licenses/by/4.0/", "by"),
        ("Attribution", "by"),
        ("by-nc", "by-nc"),
        (None, None),
    ],
)
def test_normalize_license(raw, expected):
    assert open_media.normalize_license(raw) == expected


def test_rights_class():
    assert open_media.rights_class_for_license("by") == "open"
    assert open_media.rights_class_for_license("by-nc") == "fingerprint_only"
    assert open_media.rights_class_for_license(None) == "fingerprint_only"


def test_select_top_keeps_most_popular_fraction():
    records = [{"popularity_score": p} for p in (5, 50, 1, 20, 10, 40, 30, 2, 3, 4)]
    kept = open_media.select_top(records, 0.2)
    assert [r["popularity_score"] for r in kept] == [50, 40]


def test_select_top_keeps_at_least_one():
    assert len(open_media.select_top([{"popularity_score": 1}, {"popularity_score": 2}], 0.01)) == 1
    assert open_media.select_top([], 0.5) == []


def test_openverse_rank_stands_in_for_popularity():
    source = _source("openverse")
    results = [
        {"url": "https://a/1.jpg", "title": "one", "creator": "x", "license": "cc0"},
        {"url": "https://a/2.jpg", "title": "two", "creator": "y", "license": "by-nc"},
        {"title": "no url"},
    ]
    records = open_media.parse_openverse_results(source, "images", results, offset=0, total=10)
    assert [r["external_source_url"] for r in records] == ["https://a/1.jpg", "https://a/2.jpg"]
    assert records[0]["popularity_score"] > records[1]["popularity_score"]
    assert records[0]["rights_class"] == "open"
    assert records[1]["rights_class"] == "fingerprint_only"
    assert records[0]["review_status"] == "pending"
    assert records[0]["metadata"]["creator_name"] == "x"


def test_commons_popularity_is_global_usage():
    pages = {
        "1": {
            "title": "File:A.jpg",
            "imageinfo": [
                {
                    "url": "https://upload/A.jpg",
                    "mime": "image/jpeg",
                    "descriptionurl": "https://commons/A",
                    "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": "Ann"}},
                }
            ],
            "globalusage": [{}, {}, {}],
        },
        "2": {"title": "File:B.pdf", "imageinfo": [{"url": "https://upload/B.pdf", "mime": "application/pdf"}]},
    }
    records = open_media.parse_commons_pages(_source("wikimedia_commons"), pages)
    assert len(records) == 1
    assert records[0]["popularity_score"] == 3
    assert records[0]["license"] == "by-sa"
    assert records[0]["title"] == "A.jpg"


def test_freesound_uses_preview_and_downloads():
    results = [
        {
            "id": 7,
            "name": "rain",
            "username": "u",
            "license": "http://creativecommons.org/publicdomain/zero/1.0/",
            "previews": {"preview-hq-mp3": "https://fs/7.mp3"},
            "num_downloads": 100,
            "avg_rating": 5,
        },
        {"id": 8, "previews": {}},
    ]
    records = open_media.parse_freesound_results(_source("freesound"), results)
    assert len(records) == 1
    assert records[0]["external_source_url"] == "https://fs/7.mp3"
    assert records[0]["popularity_score"] == pytest.approx(150)
    assert records[0]["media_type"] == "audio"


def test_freesound_skipped_without_key():
    with patch.dict(os.environ, {"FREESOUND_API_KEY": ""}):
        assert open_media.fetch_freesound(_source("freesound")) == []


def test_archive_docs_and_file_pick():
    docs = [{"identifier": "film1", "title": "Film", "creator": ["Studio"], "downloads": 900, "mediatype": "movies"}]
    records = open_media.parse_archive_docs(_source("internet_archive"), docs)
    assert records[0]["popularity_score"] == 900
    assert records[0]["media_type"] == "video"
    assert records[0]["metadata"]["creator_name"] == "Studio"
    files = [{"name": "film1.ogv", "format": "Ogg Video"}, {"name": "film1.mp4", "format": "h.264"}]
    assert open_media.pick_archive_file(files, "movies") == "film1.mp4"
    assert open_media.pick_archive_file([{"name": "x.txt", "format": "Text"}], "movies") is None


def test_discover_open_media_ranks_then_finalizes():
    source = _source("internet_archive", top_fraction=0.5, auto_approve=True)
    candidates = [{"popularity_score": p, "review_status": "approved"} for p in (1, 4, 3, 2)]
    finalized = []

    def finalize(records):
        finalized.extend(records)
        return records

    with patch.dict(open_media.ADAPTERS, {"internet_archive": (lambda s: candidates, finalize)}):
        kept = open_media.discover_open_media(source)
    assert [r["popularity_score"] for r in kept] == [4, 3]
    assert finalized == kept


def test_auto_approve_flag():
    source = _source("openverse", auto_approve=True)
    records = open_media.parse_openverse_results(source, "images", [{"url": "https://a/1.jpg"}], 0, 1)
    assert records[0]["review_status"] == "approved"


def test_slice_starts_repeatable_and_in_range():
    starts = slice_starts(180.0, "media-1")
    assert starts == slice_starts(180.0, "media-1")
    assert len(starts) == 3
    assert all(0 <= s <= 180.0 - SLICE_SECONDS for s in starts)
    assert slice_starts(6.0, "vine") == [0.0]


def test_seed_source_poll_cycle():
    source = _source("openverse", poll_every_hours=24)
    now = datetime.now(timezone.utc)
    assert DiscoveryScheduler._due(source, None)
    assert not DiscoveryScheduler._due(source, now - timedelta(hours=1))
    assert DiscoveryScheduler._due(source, now - timedelta(hours=25))
