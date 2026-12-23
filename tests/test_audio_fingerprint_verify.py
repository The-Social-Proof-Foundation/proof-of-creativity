"""Recognising known recordings inside a track, and ignoring what nobody can own."""

import numpy as np
import pytest

from app.services.fingerprint import (
    SAMPLE_RATE,
    copied_share,
    landmarks_from_samples,
    match_landmarks,
)


def tune(seed: int, seconds: float) -> np.ndarray:
    """A melody with overtones and changing notes, different for every seed."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(map(len, out)) < seconds * SAMPLE_RATE:
        t = np.arange(int(rng.uniform(0.12, 0.35) * SAMPLE_RATE)) / SAMPLE_RATE
        note = sum(
            np.sin(2 * np.pi * rng.uniform(180, 1200) * k * t) / k for _ in range(2) for k in (1, 2, 3)
        )
        out.append(note * np.exp(-3 * t))
    samples = np.concatenate(out)[: int(seconds * SAMPLE_RATE)]
    return (0.3 * samples / np.abs(samples).max()).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def noise(seconds: float, level: float = 0.1, seed: int = 0) -> np.ndarray:
    return (level * np.random.default_rng(seed).standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)


def hum(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tones = 0.05 * np.sin(2 * np.pi * 120 * t) + 0.03 * np.sin(2 * np.pi * 240 * t)
    return (tones + noise(seconds, 0.003)).astype(np.float32)


def shared(query, corpus: dict):
    """What the database returns: query times grouped by recording and time shift."""
    groups: dict = {}
    for media_id, landmarks in corpus.items():
        index: dict = {}
        for h, t in zip(landmarks.hashes.tolist(), landmarks.times.tolist()):
            index.setdefault(h, []).append(t)
        for h, t in zip(query.hashes.tolist(), query.times.tolist()):
            for corpus_t in index.get(h, ()):
                groups.setdefault((media_id, corpus_t - t), []).append(t)
    return [(media_id, shift, times) for (media_id, shift), times in groups.items()]


def recognise(samples, corpus):
    query = landmarks_from_samples(samples)
    return query, match_landmarks(query, shared(query, corpus))


@pytest.mark.parametrize(
    "samples",
    [silence(8), noise(8), noise(8, 0.01), np.cumsum(noise(8, 0.001)).astype(np.float32), hum(10), silence(0)],
    ids=["silence", "loud noise", "quiet noise", "rumble", "hum", "no audio"],
)
def test_silence_noise_and_hum_leave_nothing_to_own(samples):
    landmarks = landmarks_from_samples(samples)
    assert len(landmarks) == 0
    assert landmarks.sounds == ()


def test_song_starting_late_and_from_its_middle_is_recognised():
    song = tune(1, 90)
    clip = np.concatenate([silence(3.3), song[65 * SAMPLE_RATE + 77 : 80 * SAMPLE_RATE]])
    query, matches = recognise(clip, {"song": landmarks_from_samples(song), "other": landmarks_from_samples(tune(2, 60))})
    assert [m.media_id for m in matches] == ["song"]
    assert matches[0].start == pytest.approx(3.3, abs=0.6)
    assert matches[0].source_start == pytest.approx(65, abs=0.6)
    assert matches[0].similarity >= 0.95
    assert query.sounds[0][0] == pytest.approx(3.3, abs=0.4)


def test_two_songs_in_one_video_are_both_found_at_their_own_times():
    one, two = tune(3, 40), tune(4, 40)
    video = np.concatenate([one[: 8 * SAMPLE_RATE], noise(4), two[10 * SAMPLE_RATE : 20 * SAMPLE_RATE]])
    _, matches = recognise(video, {"one": landmarks_from_samples(one), "two": landmarks_from_samples(two)})
    found = {m.media_id: m for m in matches}
    assert set(found) == {"one", "two"}
    assert found["one"].end < 8.5
    assert found["two"].start == pytest.approx(12, abs=0.7)


def test_different_recordings_never_match():
    corpus = {str(seed): landmarks_from_samples(tune(seed, 30)) for seed in range(10, 22)}
    for seed in range(30, 36):
        assert recognise(tune(seed, 30), corpus)[1] == []


def test_copied_share_separates_a_copy_from_a_borrowed_sample():
    song = tune(5, 40)
    corpus = {"song": landmarks_from_samples(song)}
    copy_query, copy_matches = recognise(song[100:], corpus)
    assert copied_share(copy_query, copy_matches) >= 0.95
    mixed = np.concatenate([tune(6, 30), song[: 6 * SAMPLE_RATE]])
    mixed_query, mixed_matches = recognise(mixed, corpus)
    assert mixed_matches
    assert copied_share(mixed_query, mixed_matches) < 0.3
