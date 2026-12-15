"""ML-DSA-65 oracle wallet, pinned to myso-core's vectors (myso-types `crypto_tests.rs`)."""
import base64
import hashlib

import pytest

pytest.importorskip("dilithium_py")
from dilithium_py.ml_dsa import ML_DSA_65  # noqa: E402

from app.services.myso_wallet import MySocialWallet, _decode_mysoprivkey  # noqa: E402

# MLDSA65_TEST_SEED = [2; 32] → MLDSA65_TEST_ADDRESS in myso-core.
SEED = bytes([2] * 32)
GOLDEN_ADDRESS = "0xa44576e02f83a9e1bddac6fd742a77931d1689d9a61122eb3125dee425f6dd36"

_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _encode_mysoprivkey(blob: bytes) -> str:
    from app.services.myso_wallet import _bech32_polymod

    acc, bits, data = 0, 0, []
    for byte in blob:
        acc = (acc << 8) | byte
        bits += 8
        while bits >= 5:
            bits -= 5
            data.append((acc >> bits) & 31)
    if bits:
        data.append((acc << (5 - bits)) & 31)
    hrp = "mysoprivkey"
    expanded = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
    polymod = _bech32_polymod(expanded + data + [0] * 6) ^ 1
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(_CHARSET[d] for d in data + checksum)


@pytest.mark.parametrize(
    "key",
    [
        base64.b64encode(bytes([0x07]) + SEED).decode(),
        (bytes([0x07]) + SEED).hex(),
        "0x" + (bytes([0x07]) + SEED).hex(),
        _encode_mysoprivkey(bytes([0x07]) + SEED),
    ],
)
def test_flagged_key_formats_select_mldsa65(key):
    wallet = MySocialWallet(private_key=key)
    assert wallet.curve == "mldsa65"
    assert wallet.get_address() == GOLDEN_ADDRESS


def test_flagless_seed_with_curve():
    wallet = MySocialWallet(private_key=SEED.hex(), curve="mldsa65")
    assert wallet.get_address() == GOLDEN_ADDRESS
    assert len(bytes.fromhex(wallet.get_public_key())) == 1952


def test_transaction_signature_envelope_verifies():
    wallet = MySocialWallet(private_key=base64.b64encode(bytes([0x07]) + SEED).decode())
    tx_bytes = b"\x00\x01fake-transaction-data"
    envelope = base64.b64decode(wallet.sign_transaction_block_b64(base64.b64encode(tx_bytes).decode()))

    # flag || 3309-byte signature || 1952-byte public key = 5262 bytes.
    assert len(envelope) == 5262
    assert envelope[0] == 0x07
    sig, pk = envelope[1:3310], envelope[3310:]
    assert pk.hex() == wallet.get_public_key()
    digest = hashlib.blake2b(bytes([0, 0, 0]) + tx_bytes, digest_size=32).digest()
    assert ML_DSA_65.verify(pk, digest, sig, ctx=b"")


def test_myso_core_ed25519_bech32_vector_still_decodes():
    # Same key as myso-identity-verification's parse_mysoprivkey_format test.
    blob = _decode_mysoprivkey("mysoprivkey1qpekep5ltp9klhcajc25reg4xpxdh6hcu0th3xh8nlg9utva5dzhss4859v")
    assert blob[0] == 0x00 and len(blob) == 33
    wallet = MySocialWallet(private_key="mysoprivkey1qpekep5ltp9klhcajc25reg4xpxdh6hcu0th3xh8nlg9utva5dzhss4859v")
    assert wallet.curve == "ed25519"
    assert wallet.get_address() == "0x2458950181e415250823d6ce1d55f2b3427826a111939e0d6d38e9a1397411d8"


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        _decode_mysoprivkey("mysoprivkey1qpekep5ltp9klhcajc25reg4xpxdh6hcu0th3xh8nlg9utva5dzhss4859w")
    with pytest.raises(ValueError):
        MySocialWallet(private_key=(bytes([0x09]) + SEED).hex())
    with pytest.raises(ValueError):
        MySocialWallet(mnemonic=MySocialWallet.generate_mnemonic(), curve="mldsa65")
