"""Audio landmarks: recognise which known recordings play in a track, and when.

A track becomes (hash, time) landmarks, each hash pairing two nearby spectral peaks. The same recording
shares hashes with a constant time shift, so one track can match several recordings at different times.
Silence, background noise and steady hum produce no landmarks, so nobody can own them.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import structlog

from app.models.media import ConfidenceLevel

logger = structlog.get_logger()

SAMPLE_RATE = 8000
FFT_SIZE = 1024
HOP_LENGTH = 256
FRAMES_PER_SECOND = SAMPLE_RATE / HOP_LENGTH
MAX_AUDIO_SECONDS = 600

# Peaks: 100 Hz to 3.8 kHz, the loudest few per second, each the maximum of its neighbourhood.
MIN_BIN = 13
MAX_BIN = 486
PEAK_FREQ_RADIUS = 10
PEAK_TIME_RADIUS = 4
PEAKS_PER_SECOND = 20
FAN_OUT = 6
MIN_PAIR_FRAMES = 2
MAX_PAIR_FRAMES = 63

# What counts as sound worth recognising.
SILENCE_DBFS = -55.0
NOISE_FLATNESS = 0.91
NOISE_WINDOW_FRAMES = 16
WHITEN_RADIUS = 16
HUM_WINDOW_SECONDS = 5
HUM_MARGIN_DB = 4.0
MIN_SOUND_SECONDS = 1.0
MAX_SOUND_GAP_SECONDS = 1.0

# A match: enough hashes agreeing on one time shift, over a long enough stretch.
MIN_MATCH_VOTES = 12
MIN_MATCH_SECONDS = 3.0
MAX_MATCH_GAP_SECONDS = 5.0
FULL_CONFIDENCE_RATIO = 0.05
# Quiet edges never match, so a complete copy covers slightly less than the whole track.
FULL_COPY_COVERAGE = 0.9


@dataclass(frozen=True)
class AudioLandmarks:
    hashes: np.ndarray
    times: np.ndarray
    # (start, end) seconds holding speech, music or other recognisable sound.
    sounds: tuple[tuple[float, float], ...] = ()

    def __len__(self) -> int:
        return len(self.hashes)


@dataclass(frozen=True)
class SoundMatch:
    """One stretch of the query track recognised as part of a known recording."""

    media_id: str
    start: float
    end: float
    votes: int
    similarity: float
    source_start: float

    @property
    def seconds(self) -> float:
        return self.end - self.start

    def overlap(self, other: "SoundMatch") -> float:
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))


def decode_audio(file_path: str) -> np.ndarray:
    """First audio stream as mono float samples; empty when the file has no audio."""
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", file_path,
            "-map", "0:a:0?", "-t", str(MAX_AUDIO_SECONDS), "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "s16le", "pipe:1",
        ],
        capture_output=True,
        timeout=300,
    )
    if result.returncode != 0 and not result.stdout:
        message = result.stderr.decode(errors="replace").strip()
        if "does not contain any stream" in message:
            return np.zeros(0, dtype=np.float32)
        raise RuntimeError(f"audio decode failed: {message}")
    samples = np.frombuffer(result.stdout[: len(result.stdout) // 2 * 2], dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def _power_spectrogram(samples: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(samples, FFT_SIZE)[::HOP_LENGTH]
    window = np.hanning(FFT_SIZE).astype(np.float32)
    out = np.empty((len(frames), MAX_BIN), dtype=np.float32)
    for start in range(0, len(frames), 2048):
        chunk = np.fft.rfft(frames[start : start + 2048] * window, axis=1)[:, :MAX_BIN]
        out[start : start + len(chunk)] = chunk.real**2 + chunk.imag**2
    return out


def _moving_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Centred mean over `width` rows, shorter at the edges."""
    total = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0, dtype=np.float64)])
    rows = np.arange(len(values))
    low = np.maximum(rows - width // 2, 0)
    high = np.minimum(rows + width - width // 2, len(values))
    count = (high - low).reshape(-1, *([1] * (values.ndim - 1)))
    return (total[high] - total[low]) / count


def _moving_max(values: np.ndarray, radius: int, axis: int) -> np.ndarray:
    moved = np.moveaxis(values, axis, -1)
    padded = np.pad(moved, [(0, 0)] * (moved.ndim - 1) + [(radius, radius)], constant_values=-np.inf)
    out = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=-1).max(axis=-1)
    return np.moveaxis(out, -1, axis)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _flatness(spectrum: np.ndarray) -> np.ndarray:
    """1.0 when every frequency is equally strong, near 0 when a few stand out."""
    return np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)


def _steady_level(power: np.ndarray) -> np.ndarray:
    """Typical power of each frequency over the surrounding seconds, one row per second."""
    second = int(FRAMES_PER_SECOND)
    reach = HUM_WINDOW_SECONDS * second
    centres = range(0, len(power), second)
    return np.stack([np.median(power[max(0, c - reach) : c + reach : 3], axis=0) for c in centres])


def _sound_mask(samples: np.ndarray, power: np.ndarray, steady: np.ndarray) -> np.ndarray:
    """Frames that hold recognisable sound rather than silence, noise or a steady hum."""
    count = len(power)
    frames = np.lib.stride_tricks.sliding_window_view(samples, FFT_SIZE)[::HOP_LENGTH]
    loudness = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    # Averaged over half a second, noise of any colour is flat next to its neighbouring frequencies,
    # and a hum is flat next to its own past. Speech and music keep standing out from both.
    smooth = _moving_mean(power, NOISE_WINDOW_FRAMES)[:, MIN_BIN:] + 1e-9
    nearby = _moving_mean(smooth.T, 2 * WHITEN_RADIUS + 1).T
    usual = steady[np.arange(count) // int(FRAMES_PER_SECOND), MIN_BIN:] + 1e-9
    flatness = np.maximum(_flatness(smooth / nearby), _flatness(smooth / usual))
    mask = (loudness > SILENCE_DBFS) & (flatness < NOISE_FLATNESS)

    gap = MAX_SOUND_GAP_SECONDS * FRAMES_PER_SECOND
    for start, end in _runs(~mask):
        if 0 < start and end < count and end - start <= gap:
            mask[start:end] = True
    for start, end in _runs(mask):
        if end - start < MIN_SOUND_SECONDS * FRAMES_PER_SECOND:
            mask[start:end] = False
    return mask


def _find_peaks(
    power: np.ndarray, steady: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    db = 10 * np.log10(power + 1e-10)
    db[:, :MIN_BIN] = -np.inf
    local_max = _moving_max(_moving_max(db, PEAK_FREQ_RADIUS, 1), PEAK_TIME_RADIUS, 0)
    times, bins = np.nonzero((db >= local_max) & mask[:, None] & np.isfinite(db))
    second = int(FRAMES_PER_SECOND)
    values = db[times, bins]
    keep = values - 10 * np.log10(steady[times // second, bins] + 1e-10) >= HUM_MARGIN_DB
    times, bins, values = times[keep], bins[keep], values[keep]

    order = np.lexsort((-values, times // second))
    blocks = (times // second)[order]
    first = np.searchsorted(blocks, blocks)
    chosen = np.sort(order[np.arange(len(order)) - first < PEAKS_PER_SECOND])
    return times[chosen], bins[chosen]


def _pair_peaks(times: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hashes: list[np.ndarray] = []
    anchors: list[np.ndarray] = []
    paired = np.zeros(len(times), dtype=np.int64)
    for step in range(1, len(times)):
        delta = times[step:] - times[:-step]
        if delta.min(initial=MAX_PAIR_FRAMES + 1) > MAX_PAIR_FRAMES or (paired >= FAN_OUT).all():
            break
        ok = (delta >= MIN_PAIR_FRAMES) & (delta <= MAX_PAIR_FRAMES) & (paired[:-step] < FAN_OUT)
        index = np.flatnonzero(ok)
        paired[index] += 1
        hashes.append((bins[index] << 15) | (bins[index + step] << 6) | delta[index])
        anchors.append(times[index])
    if not hashes:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(hashes), np.concatenate(anchors)


def landmarks_from_samples(samples: np.ndarray) -> AudioLandmarks:
    empty = np.zeros(0, dtype=np.int64)
    if len(samples) < FFT_SIZE:
        return AudioLandmarks(empty, empty)
    power = _power_spectrogram(samples)
    steady = _steady_level(power)
    mask = _sound_mask(samples, power, steady)
    if not mask.any():
        return AudioLandmarks(empty, empty)
    times, bins = _find_peaks(power, steady, mask)
    hashes, anchors = _pair_peaks(times, bins)
    sounds = tuple(
        (round(a / FRAMES_PER_SECOND, 2), round(b / FRAMES_PER_SECOND, 2)) for a, b in _runs(mask)
    )
    return AudioLandmarks(hashes, anchors, sounds)


def fingerprint_audio(file_path: str) -> AudioLandmarks:
    """Landmarks for an audio file or a video's first audio track."""
    landmarks = landmarks_from_samples(decode_audio(file_path))
    logger.info("Audio fingerprinted", landmarks=len(landmarks), sounds=landmarks.sounds)
    return landmarks


def match_landmarks(
    query: AudioLandmarks,
    shared: Iterable[tuple[str, int, Iterable[int]]],
) -> list[SoundMatch]:
    """Turn shared hashes, grouped as (media_id, time shift, query times), into recognised stretches."""
    by_media: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for media_id, shift, times in shared:
        by_media[media_id][int(shift)].extend(int(t) for t in times)

    query_times = np.sort(query.times)
    max_gap = MAX_MATCH_GAP_SECONDS * FRAMES_PER_SECOND
    out: list[SoundMatch] = []
    for media_id, shifts in by_media.items():
        found: list[SoundMatch] = []
        for shift in shifts:
            # Cutting a track off the frame grid splits its votes between neighbouring shifts.
            times = np.sort(np.concatenate([shifts[s] for s in (shift - 1, shift, shift + 1) if s in shifts]))
            if len(times) < MIN_MATCH_VOTES:
                continue
            for part in np.split(times, np.flatnonzero(np.diff(times) > max_gap) + 1):
                seconds = (part[-1] - part[0]) / FRAMES_PER_SECOND
                if len(part) < MIN_MATCH_VOTES or seconds < MIN_MATCH_SECONDS:
                    continue
                low, high = np.searchsorted(query_times, [part[0], part[-1] + 1])
                ratio = len(part) / max(1, high - low)
                found.append(
                    SoundMatch(
                        media_id=media_id,
                        start=round(float(part[0]) / FRAMES_PER_SECOND, 2),
                        end=round(float(part[-1]) / FRAMES_PER_SECOND, 2),
                        votes=len(part),
                        similarity=min(1.0, ratio / FULL_CONFIDENCE_RATIO),
                        source_start=round(max(0.0, float(part[0] + shift)) / FRAMES_PER_SECOND, 2),
                    )
                )
        out.extend(strongest_without_overlap(found))
    return sorted(out, key=lambda m: (-m.votes, m.start))


def strongest_without_overlap(matches: Iterable[SoundMatch]) -> list[SoundMatch]:
    """Keep the best match for each stretch of the track."""
    kept: list[SoundMatch] = []
    for match in sorted(matches, key=lambda m: (-m.votes, m.start)):
        if all(match.overlap(other) < 0.5 * min(match.seconds, other.seconds) for other in kept):
            kept.append(match)
    return kept


def copied_share(query: AudioLandmarks, matches: Iterable[SoundMatch]) -> float:
    """How much of a track's sound is one recording, 0 to 1. Borrowing a few seconds stays low."""
    total = sum(end - start for start, end in query.sounds)
    if total <= 0:
        return 0.0
    covered = sum(match.seconds * match.similarity for match in matches)
    return min(1.0, covered / (total * FULL_COPY_COVERAGE))


def confidence_level(similarity: float) -> ConfidenceLevel:
    if similarity >= 0.9:
        return ConfidenceLevel.HIGH
    if similarity >= 0.5:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW
