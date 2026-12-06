"""TikTok discovery source: URL parsing, oEmbed, adapter records, wallet routing."""

import asyncio
import os
from unittest.mock import AsyncMock, patch

from app.discovery.context import discovered_context
from app.discovery.sources.config_loader import SourceConfig, SourceEntry
from app.discovery.sources.registry import discover_manual_curated, discover_source
from app.discovery.tiktok import (
    is_tiktok_url,
    parse_oembed,
    parse_tiktok_url,
    verified_wallet_for_tiktok_handle,
)


def _tiktok_source(*entries: SourceEntry) -> SourceConfig:
    return SourceConfig(
        id="tiktok-curated",
        adapter_type="tiktok",
        domain="creative",
        content_kind="media",
        trust_score=0.8,
        enabled=True,
        entries=list(entries),
    )


def test_parse_tiktok_video_url_canonicalizes():
    ref = parse_tiktok_url("https://m.tiktok.com/@Ada.Codes/video/7301234567890123456?is_from_webapp=1")
    assert ref is not None
    assert ref.handle == "ada.codes"
    assert ref.video_id == "7301234567890123456"
    assert ref.url == "https://www.tiktok.com/@Ada.Codes/video/7301234567890123456"


def test_short_links_keep_url_without_handle():
    ref = parse_tiktok_url("https://vm.tiktok.com/ZMabc123/")
    assert ref is not None and ref.handle is None and ref.video_id is None
    assert parse_tiktok_url("https://example.com/@ada/video/1") is None
    assert not is_tiktok_url("https://nottiktok.com/x")


def test_parse_oembed():
    oembed = parse_oembed(
        {"author_unique_id": "Ada.Codes", "thumbnail_url": "https://p16.tiktokcdn.com/x.jpeg", "title": "hi"}
    )
    assert oembed.author_handle == "ada.codes"
    assert oembed.thumbnail_url == "https://p16.tiktokcdn.com/x.jpeg"
    assert parse_oembed({}).thumbnail_url is None


def test_tiktok_adapter_records_use_page_url_and_handle():
    source = _tiktok_source(
        SourceEntry(url="https://www.tiktok.com/@ada/video/42", title="clip"),
        SourceEntry(url="https://www.tiktok.com/@ada/video/43", creator_tiktok_handle="@Override"),
        SourceEntry(url="https://example.com/not-tiktok.png"),
    )
    with patch.dict(os.environ, {"DISCOVERY_TIKTOK_ENABLED": "1"}, clear=False):
        records = discover_source(source)
    assert [r["external_source_url"] for r in records] == [
        "https://www.tiktok.com/@ada/video/42",
        "https://www.tiktok.com/@ada/video/43",
    ]
    assert records[0]["media_type"] == "image"
    assert records[0]["metadata"]["creator_tiktok_handle"] == "ada"
    assert records[0]["metadata"]["platform"] == "tiktok"
    assert records[1]["metadata"]["creator_tiktok_handle"] == "override"


def test_tiktok_adapter_can_be_disabled():
    source = _tiktok_source(SourceEntry(url="https://www.tiktok.com/@ada/video/42"))
    with patch.dict(os.environ, {"DISCOVERY_TIKTOK_ENABLED": "0"}, clear=False):
        assert discover_source(source) == []


def test_manual_curated_entries_can_name_a_tiktok_creator():
    source = SourceConfig(
        id="curated",
        adapter_type="manual_curated",
        enabled=True,
        entries=[SourceEntry(url="https://cdn.example/a.png", creator_tiktok_handle="Ada")],
    )
    with patch.dict(os.environ, {"POC_USE_MANUAL_CURATED": "1"}, clear=False):
        records = discover_manual_curated(source)
    assert records[0]["metadata"]["creator_tiktok_handle"] == "ada"


def test_embedding_provenance_carries_tiktok_handle():
    ctx = discovered_context(discovery_asset_id="a1", creator_tiktok_handle="ada")
    assert ctx.provenance_metadata()["creator_tiktok_handle"] == "ada"
    assert "creator_tiktok_handle" not in discovered_context(discovery_asset_id="a2").provenance_metadata()


def test_verified_wallet_lookup_uses_identity_service():
    with patch(
        "app.services.identity_verification_client.IdentityVerificationClient.wallet_for_tiktok_username",
        new=AsyncMock(return_value="0xabc"),
    ) as lookup, patch.dict(os.environ, {"MYSO_IDENTITY_VERIFICATION_URL": "https://id.example"}, clear=False):
        assert asyncio.run(verified_wallet_for_tiktok_handle("@Ada")) == "0xabc"
        lookup.assert_awaited_once_with("ada")


def test_verified_wallet_lookup_degrades_to_none():
    with patch.dict(os.environ, {"MYSO_IDENTITY_VERIFICATION_URL": ""}, clear=False):
        assert asyncio.run(verified_wallet_for_tiktok_handle("ada")) is None
    with patch(
        "app.services.identity_verification_client.IdentityVerificationClient.wallet_for_tiktok_username",
        new=AsyncMock(side_effect=RuntimeError("down")),
    ), patch.dict(os.environ, {"MYSO_IDENTITY_VERIFICATION_URL": "https://id.example"}, clear=False):
        assert asyncio.run(verified_wallet_for_tiktok_handle("ada")) is None
    assert asyncio.run(verified_wallet_for_tiktok_handle(None)) is None
