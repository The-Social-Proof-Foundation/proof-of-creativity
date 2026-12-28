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


def test_owners_route_trims_ids_and_caps_the_batch(monkeypatch):
    import asyncio

    from app.api.rest import seed_catalog

    seen = {}

    def fake_owners(self, network, asset_ids):
        seen["network"], seen["ids"] = network, asset_ids
        return [{"discovery_asset_id": asset_ids[0], "x_handle": "ann", "vault_username": "x_ann", "vault_claimed": False}]

    monkeypatch.setattr(DiscoveryStore, "seed_owners", fake_owners)
    ids = ",".join([" a ", "", "b"] + [f"id{i}" for i in range(300)])
    result = asyncio.run(seed_catalog.list_owners(ids=ids, network="testnet"))
    assert seen["ids"][:2] == ["a", "b"]
    assert len(seen["ids"]) == seed_catalog.MAX_OWNER_IDS
    assert result["owners"][0]["vault_username"] == "x_ann"
