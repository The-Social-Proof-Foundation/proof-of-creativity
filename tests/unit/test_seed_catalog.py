"""Seed catalog: service key, item shape and the post attribution verdict."""

import hashlib
import hmac
from datetime import datetime, timezone

import pytest
from fastapi import HTTPException

from app.api.rest.seed_catalog import (
    catalog_item,
    seed_attribution_status,
    signed_message,
    verify_service_signature,
)

RING = {"k1": "s" * 40}
NOW = 1_800_000_000.0


def _sign(method="GET", path="/oracle/seed/catalog?limit=5", body=b"", ts=str(int(NOW)), secret=RING["k1"]):
    return hmac.new(secret.encode(), signed_message(ts, method, path, body), hashlib.sha256).hexdigest()


def _verify(**overrides):
    args = dict(
        key_ring=RING, key_id="k1", timestamp=str(int(NOW)), signature=_sign(), method="GET",
        path_and_query="/oracle/seed/catalog?limit=5", body=b"", now=NOW,
    )
    args.update(overrides)
    verify_service_signature(**args)


def test_a_signed_request_passes():
    _verify()


@pytest.mark.parametrize(
    "overrides",
    [
        {"key_id": "nope"},
        {"signature": "0" * 64},
        {"path_and_query": "/oracle/seed/anchors"},
        {"method": "POST"},
        {"now": NOW + 120},
    ],
)
def test_wrong_key_path_method_or_stale_time_is_refused(overrides):
    with pytest.raises(HTTPException) as err:
        _verify(**overrides)
    assert err.value.status_code == 401


def test_without_the_shared_key_ring_the_routes_are_off():
    with pytest.raises(HTTPException) as err:
        _verify(key_ring={})
    assert err.value.status_code == 503


def test_catalog_item_carries_credit_and_license():
    item = catalog_item(
        {
            "discovery_asset_id": "d1",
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
    assert item["creator_name"] == "Ann"
    assert item["license"] == "by"
    assert item["source_page_url"] == "https://commons/File:X"


def test_attribution_verdict():
    post = {"media_asset_ids": ["0xA1"]}
    assert seed_attribution_status(None, None, "0xa1") == "pending"
    assert seed_attribution_status(post, None, None) == "pending"
    assert seed_attribution_status(post, None, "0xa1") == "pending"
    assert seed_attribution_status(post, {"composition_status": 2}, "0xa1") == "attributed"
    assert seed_attribution_status({"media_asset_ids": ["0xb2"]}, None, "0xa1") == "unattributed"
