"""Seed admin routes: only a signed request from a PoCAdminCap holder gets in."""

import time
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.rest import seed_admin
from app.services import poc_admin_auth
from app.services.myso_wallet import MySocialWallet
from app.services.poc_admin_auth import AdminAuthUnavailable, admin_message, sign_admin_message

SOURCES = "/oracle/admin/seed/sources"
WALLET = MySocialWallet(private_key="0x" + "11" * 32)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MYSO_NETWORKS", "testnet")
    monkeypatch.setattr(seed_admin.store, "list_sources", lambda: [])
    monkeypatch.setattr(seed_admin.store, "update_source", lambda *_a, **_k: True)
    app = FastAPI()
    app.include_router(seed_admin.router)
    return TestClient(app)


def _headers(path=SOURCES, method="GET", body=b"", network="testnet", age_ms=0):
    timestamp_ms = int(time.time() * 1000) - age_ms
    message = admin_message(network=network, method=method, path=path, body=body, timestamp_ms=timestamp_ms)
    return {
        "X-Admin-Address": WALLET.get_address(),
        "X-Admin-Timestamp": str(timestamp_ms),
        "X-Admin-Signature": sign_admin_message(WALLET, message),
    }


def _chain(signed: list[bytes], has_cap=True):
    """Stands in for GraphQL: accepts only the messages in `signed`."""
    import base64

    def answer(_profile, variables):
        nodes = [{"address": "0xcap"}] if has_cap else []
        success = base64.b64decode(variables["bytes"]) in signed
        return {"data": {"verifySignature": {"success": success}, "address": {"objects": {"nodes": nodes}}}}

    return patch.object(poc_admin_auth, "_query_chain", answer)


def _message(headers, **kwargs):
    fields = {"network": "testnet", "method": "GET", "path": SOURCES, "body": b"", **kwargs}
    return admin_message(timestamp_ms=int(headers["X-Admin-Timestamp"]), **fields)


def test_cap_holder_gets_in(client):
    headers = _headers()
    with _chain([_message(headers)]):
        assert client.get(SOURCES, headers=headers).status_code == 200


def test_wallet_without_the_cap_is_refused(client):
    headers = _headers()
    with _chain([_message(headers)], has_cap=False):
        assert client.get(SOURCES, headers=headers).status_code == 403


def test_unsigned_or_old_key_requests_are_refused(client):
    with patch.object(poc_admin_auth, "_query_chain", side_effect=AssertionError("must not reach the chain")):
        assert client.get(SOURCES).status_code == 401
        assert client.get(SOURCES, headers={"X-Admin-Key": "k" * 40}).status_code == 401
        assert client.get(SOURCES, headers=_headers(age_ms=6 * 60 * 1000)).status_code == 401


def test_signature_only_covers_the_request_it_was_made_for(client):
    path, body = f"{SOURCES}/a", b'{"enabled": true}'
    headers = _headers(path=path, method="PATCH", body=body)
    with _chain([_message(headers, method="PATCH", path=path, body=body)]):
        assert client.patch(path, content=body, headers=headers).status_code == 200
        assert client.patch(path, content=b'{"enabled": false}', headers=headers).status_code == 401
        assert client.patch(f"{SOURCES}/b", content=body, headers=headers).status_code == 401
        assert client.patch(f"{path}?x=1", content=body, headers=headers).status_code == 401


def test_inactive_network_is_refused(client):
    assert client.get(f"{SOURCES}?network=mainnet", headers=_headers()).status_code == 400


def test_closed_when_the_chain_cannot_answer(client):
    with patch.object(poc_admin_auth, "_query_chain", side_effect=AdminAuthUnavailable("down")):
        assert client.get(SOURCES, headers=_headers()).status_code == 503
    with patch.object(poc_admin_auth, "_query_chain", return_value={"data": None, "errors": [{"message": "x"}]}):
        assert client.get(SOURCES, headers=_headers()).status_code == 503
