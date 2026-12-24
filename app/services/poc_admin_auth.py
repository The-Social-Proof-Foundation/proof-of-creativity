"""Admin access by wallet: the caller signs the request and must own a `PoCAdminCap` on chain.

There is no shared secret. The signature covers the network, method, path, body and time, so it
only works for that one request, and only for a few minutes.
"""

from __future__ import annotations

import base64
import hashlib
import re
import time
from typing import Any

import requests
import structlog

from app.chain.graphql_session import resolve_graphql_url, resolve_platform_package_address
from app.network_config import NetworkProfile
from app.services.myso_wallet import MySocialWallet

logger = structlog.get_logger()

MAX_REQUEST_AGE_MS = 5 * 60 * 1000
_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]{1,64}")
_PERSONAL_MESSAGE_INTENT = bytes([3, 0, 0])

_ADMIN_QUERY = """
query PocAdminAuth($bytes: Base64!, $signature: Base64!, $author: MySoAddress!, $capType: String!) {
  verifySignature(bytes: $bytes, signature: $signature, intentScope: PERSONAL_MESSAGE, author: $author) {
    success
    error
  }
  address(address: $author) {
    objects(first: 1, filter: { type: $capType }) { nodes { address } }
  }
}
"""


class AdminAuthError(Exception):
    """The caller isn't allowed in: 401 for a bad signature, 403 for a missing cap."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class AdminAuthUnavailable(Exception):
    """The chain couldn't be asked, so nobody can be let in."""


def admin_message(*, network: str, method: str, path: str, body: bytes, timestamp_ms: int) -> bytes:
    """The text an admin wallet signs. `path` includes the query string."""
    return "\n".join(
        [
            "MySocial PoC admin request",
            f"network: {network}",
            f"request: {method.upper()} {path}",
            f"body-sha256: {hashlib.sha256(body).hexdigest()}",
            f"timestamp: {timestamp_ms}",
        ]
    ).encode("utf-8")


def _bcs_bytes(value: bytes) -> bytes:
    length, prefix = len(value), bytearray()
    while length >= 0x80:
        prefix.append(length & 0x7F | 0x80)
        length >>= 7
    prefix.append(length)
    return bytes(prefix) + value


def sign_admin_message(wallet: MySocialWallet, message: bytes) -> str:
    """Base64 `flag || signature || public key`, the same as a wallet's personal-message signature."""
    signature = wallet.sign_transaction(_PERSONAL_MESSAGE_INTENT + _bcs_bytes(message))
    flags = {"ed25519": 0x00, "mldsa65": 0x07}
    if wallet.curve not in flags:
        raise ValueError(f"Admin signing supports ed25519 and mldsa65 keys, not {wallet.curve}")
    return base64.b64encode(
        bytes([flags[wallet.curve]]) + bytes.fromhex(signature) + bytes.fromhex(wallet.get_public_key())
    ).decode()


def _query_chain(profile: NetworkProfile, variables: dict[str, str]) -> dict[str, Any]:
    try:
        response = requests.post(
            resolve_graphql_url(profile), json={"query": _ADMIN_QUERY, "variables": variables}, timeout=15
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise AdminAuthUnavailable(str(exc)) from exc


def verify_admin_request(
    profile: NetworkProfile, *, message: bytes, address: str, signature: str, timestamp_ms: int
) -> str:
    """Return the admin's address, or raise. Anything short of a clear yes from the chain is a no."""
    if abs(int(time.time() * 1000) - timestamp_ms) > MAX_REQUEST_AGE_MS:
        raise AdminAuthError(401, "The signed request has expired")
    if not _ADDRESS_RE.fullmatch(address):
        raise AdminAuthError(401, "Invalid admin address")
    try:
        base64.b64decode(signature, validate=True)
    except ValueError as exc:
        raise AdminAuthError(401, "Invalid admin signature") from exc

    package = resolve_platform_package_address(profile)
    payload = _query_chain(
        profile,
        {
            "bytes": base64.b64encode(message).decode(),
            "signature": signature,
            "author": address,
            "capType": f"{package}::proof_of_creativity::PoCAdminCap",
        },
    )
    data = payload.get("data") or {}
    verified = data.get("verifySignature")
    if verified is None:
        # A malformed signature is reported as a query error rather than `success: false`.
        errors = payload.get("errors") or []
        logger.warning("PoC admin signature could not be checked", errors=errors)
        if any((e.get("extensions") or {}).get("code") == "BAD_USER_INPUT" for e in errors):
            raise AdminAuthError(401, "Invalid admin signature")
        raise AdminAuthUnavailable("the signature check returned no result")
    if verified.get("success") is not True:
        raise AdminAuthError(401, "Invalid admin signature")

    objects = (data.get("address") or {}).get("objects")
    if objects is None and payload.get("errors"):
        raise AdminAuthUnavailable("the PoCAdminCap lookup failed")
    if not (objects or {}).get("nodes"):
        raise AdminAuthError(403, "This wallet does not hold a PoCAdminCap")
    return address
