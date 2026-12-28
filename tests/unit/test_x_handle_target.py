"""Kind 3 dispute targets for X handles."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.chain.move_address import identity_beneficiary_address
from app.services import rights_resolution as rr

DIRECTORY = "0x" + "d" * 64
SHARD = "0x" + "5" * 64


@pytest.fixture
def chain(monkeypatch):
    state = {"existing": None, "available": True, "shard_username": None}
    monkeypatch.setattr(
        rr, "get_network_profile", lambda _net: SimpleNamespace(objects={"username_beneficiary_directory": DIRECTORY})
    )
    monkeypatch.setattr(rr, "fetch_username_beneficiary_by_identity", lambda *_a, **_k: state["existing"])
    monkeypatch.setattr(rr, "fetch_username_availability", lambda _c, _u: state["available"])

    def shard(_chain, username, *, directory_id):
        assert directory_id == DIRECTORY
        state["shard_username"] = username
        return SHARD

    monkeypatch.setattr(rr, "resolve_username_beneficiary_shard_id", shard)
    return state


def test_new_handle_targets_the_derived_vault(chain):
    target = rr.resolve_x_handle_target("testnet", "@Some_Creator")

    hash_hex = "0x" + b"some_creator".hex()
    assert target["identity_hash"] == hash_hex
    assert target["identity_source"] == 1
    assert target["username"] == "x_some_creator"
    assert target["beneficiary_id"] is None
    assert target["beneficiary_address"] == identity_beneficiary_address(hash_hex)
    assert target["submit_function"] == "submit_media_asset_rights_dispute_for_new_offchain_identity_from_parts"
    assert target["shard_id"] == SHARD and chain["shard_username"] == "x_some_creator"


def test_existing_vault_is_reused(chain):
    chain["existing"] = {
        "beneficiaryId": "0x" + "b" * 64,
        "beneficiaryAddress": "0x" + "a" * 64,
        "username": "x_some_creator",
    }
    target = rr.resolve_x_handle_target("testnet", "some_creator")

    assert target["beneficiary_id"] == "0x" + "b" * 64
    assert target["beneficiary_address"] == "0x" + "a" * 64
    assert target["submit_function"] == "submit_media_asset_rights_dispute_for_offchain_identity_from_parts"


def test_resolved_target_round_trips_through_submit(chain):
    target = rr.resolve_x_handle_target("testnet", "some_creator")
    claims = [{"claim_type": 1, "claimant": target["beneficiary_address"]}]
    again = rr.resolve_rights_target(
        "testnet",
        claims,
        {"kind": 3, "handle": target["handle"], "identity_hash": target["identity_hash"], "identity_source": 1},
    )
    assert again["beneficiary_address"] == target["beneficiary_address"]
    assert again["submit_function"] == target["submit_function"]


@pytest.mark.parametrize("handle", ["", "has space", "way_too_long_handle_x", "dot.name"])
def test_rejects_invalid_handles(chain, handle):
    with pytest.raises(rr.RightsResolutionError):
        rr.resolve_x_handle_target("testnet", handle)


def test_rejects_taken_namespace(chain):
    chain["available"] = False
    with pytest.raises(rr.RightsResolutionError):
        rr.resolve_x_handle_target("testnet", "some_creator")
