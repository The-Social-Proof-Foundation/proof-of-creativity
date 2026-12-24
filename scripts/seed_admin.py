#!/usr/bin/env python3
"""Call a seed admin route, signed by the wallet that holds the PoCAdminCap.

    venv/bin/python scripts/seed_admin.py --url https://<server> --network testnet GET /oracle/admin/seed/sources
    venv/bin/python scripts/seed_admin.py --url https://<server> --network testnet \
        POST /oracle/admin/seed/assets/<id>/review '{"action": "approve"}'

It asks for the private key each time. The key stays on this machine; only the signature is sent.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.myso_wallet import MySocialWallet  # noqa: E402
from app.services.poc_admin_auth import admin_message, sign_admin_message  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Call a seed admin route as the PoCAdminCap holder")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server address")
    parser.add_argument("--network", required=True, help="Network the server runs on, such as testnet")
    parser.add_argument("method", type=str.upper, choices=["GET", "POST", "PATCH"])
    parser.add_argument("path", help="Path and query string, such as /oracle/admin/seed/assets?limit=20")
    parser.add_argument("body", nargs="?", help="JSON body")
    args = parser.parse_args()

    body = json.dumps(json.loads(args.body)).encode() if args.body else b""
    wallet = MySocialWallet(private_key=getpass.getpass("Admin private key (mysoprivkey1...): "))
    timestamp_ms = int(time.time() * 1000)
    message = admin_message(
        network=args.network, method=args.method, path=args.path, body=body, timestamp_ms=timestamp_ms
    )
    response = requests.request(
        args.method,
        args.url.rstrip("/") + args.path,
        data=body or None,
        headers={
            "Content-Type": "application/json",
            "X-Admin-Address": wallet.get_address(),
            "X-Admin-Timestamp": str(timestamp_ms),
            "X-Admin-Signature": sign_admin_message(wallet, message),
        },
        timeout=120,
    )
    print(response.status_code, response.text)
    return 0 if response.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
