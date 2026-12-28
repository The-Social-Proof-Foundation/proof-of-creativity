"""Public seed catalog: item shape and the admin import controls' bounds."""

from datetime import datetime, timezone

from app.api.rest.seed_catalog import catalog_item
from app.discovery.store import DiscoveryStore


def test_catalog_item_carries_anchor_credit_and_license():
    item = catalog_item(
        {
            "discovery_asset_id": "d1",
            "anchor_asset_id": "0xa1",
            "external_source_url": "https://commons/x.jpg",
            "media_type": "image",
            "license": "by",
            "popularity_score": 4.0,
            "slice_test_status": None,
            "updated_at": datetime(2026, 12, 28, tzinfo=timezone.utc),
            "source": "wikimedia_commons",
            "canonical_metadata": '{"title": "X", "creator_name": "Ann", "license_url": "https://cc/by", "source_page_url": "https://commons/File:X"}',
        }
    )
    assert item["anchor_asset_id"] == "0xa1"
    assert item["creator_name"] == "Ann"
    assert item["license"] == "by"
    assert item["source_page_url"] == "https://commons/File:X"


def test_import_settings_have_bounds_for_every_editable_field():
    assert set(DiscoveryStore.IMPORT_SETTINGS) == {
        "ramp_start", "ramp_per_day", "total_target", "max_failure_rate", "paused",
    }
