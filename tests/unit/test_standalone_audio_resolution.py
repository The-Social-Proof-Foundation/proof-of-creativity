from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.services.standalone_audio_resolution import AUDIO_FINGERPRINT_PREFIX, verify_audio_commitments


def test_verify_audio_commitments_uses_the_file_hash(tmp_path: Path) -> None:
    source = tmp_path / "tone.m4a"
    source.write_bytes(b"audio bytes")
    digest = hashlib.sha256(b"audio bytes").digest()
    fingerprint = hashlib.sha256(AUDIO_FINGERPRINT_PREFIX + digest).hexdigest()
    verify_audio_commitments(
        str(source),
        content_commitment_hex=digest.hex(),
        observed_fingerprint_commitment_hex=fingerprint,
    )
    with pytest.raises(ValueError, match="fingerprint commitment mismatch"):
        verify_audio_commitments(
            str(source),
            content_commitment_hex=digest.hex(),
            observed_fingerprint_commitment_hex="00" * 32,
        )


def test_verify_audio_commitments_rejects_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "bad.m4a"
    source.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="content commitment mismatch"):
        verify_audio_commitments(
            str(source),
            content_commitment_hex="00" * 32,
            observed_fingerprint_commitment_hex="00" * 32,
        )
