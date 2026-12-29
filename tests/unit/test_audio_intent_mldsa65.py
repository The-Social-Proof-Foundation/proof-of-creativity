import base64
import hashlib

import pytest

pytest.importorskip("dilithium_py")
from dilithium_py.ml_dsa import ML_DSA_65  # noqa: E402

from app.services.media_asset_submission import (  # noqa: E402
    _uleb128,
    audio_rights_intent_hash,
    verify_audio_rights_intent_signature,
)

INTENT = {"version": 1, "trackId": "t"}


def _signed(seed: bytes) -> tuple[str, str]:
    public_key, secret_key = ML_DSA_65.key_derive(seed)
    message = audio_rights_intent_hash(INTENT).encode()
    digest = hashlib.blake2b(bytes([3, 0, 0]) + _uleb128(len(message)) + message, digest_size=32).digest()
    signature = ML_DSA_65.sign(secret_key, digest, ctx=b"")
    owner = "0x" + hashlib.blake2b(b"\x07" + public_key, digest_size=32).hexdigest()
    return base64.b64encode(b"\x07" + signature + public_key).decode(), owner


def test_mldsa65_owner_signature_is_accepted():
    signature, owner = _signed(bytes([2] * 32))
    verify_audio_rights_intent_signature(intent=INTENT, wallet_signature=signature, expected_owner=owner)


def test_mldsa65_signature_from_another_wallet_or_intent_is_refused():
    signature, owner = _signed(bytes([2] * 32))
    _, other = _signed(bytes([3] * 32))
    with pytest.raises(ValueError, match="does not match its owner"):
        verify_audio_rights_intent_signature(intent=INTENT, wallet_signature=signature, expected_owner=other)
    with pytest.raises(ValueError, match="signature is invalid"):
        verify_audio_rights_intent_signature(
            intent={**INTENT, "trackId": "x"}, wallet_signature=signature, expected_owner=owner
        )


def test_multisig_signature_is_checked_by_the_chain():
    signature = base64.b64encode(b"\x03\x01").decode()
    asked = []

    def verify(message, given, author):
        asked.append((message, given, author))
        return author == "0x1"

    check = {"intent": INTENT, "wallet_signature": signature, "verify_on_chain": verify}
    verify_audio_rights_intent_signature(**check, expected_owner="0x1")
    assert asked == [(audio_rights_intent_hash(INTENT).encode(), signature, "0x1")]
    with pytest.raises(ValueError, match="signature is invalid"):
        verify_audio_rights_intent_signature(**check, expected_owner="0x2")
    with pytest.raises(ValueError, match="not supported"):
        verify_audio_rights_intent_signature(intent=INTENT, wallet_signature=signature, expected_owner="0x1")
