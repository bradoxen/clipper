"""Automatic removal of silent pauses, keeping any pause filled with game sound."""

import wave
from pathlib import Path

import numpy as np

FRAME_S = 0.1
MIN_SILENCE_S = 0.7
KEEP_MARGIN_S = 0.15
SILENCE_DB = -40.0
MIN_KEPT_S = 15.0


def frame_levels_db(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    frame = max(1, int(sample_rate * FRAME_S))
    count = len(samples) // frame
    if count == 0:
        return np.zeros(0)
    frames = samples[: count * frame].reshape(count, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-5))


def keep_ranges_from_levels(levels_db: np.ndarray, duration_s: float) -> list[tuple[float, float]]:
    """Ranges to keep, in seconds, after removing long quiet stretches."""
    quiet = levels_db < SILENCE_DB
    ranges: list[tuple[float, float]] = []
    cursor = 0.0
    index = 0
    while index < len(quiet):
        if not quiet[index]:
            index += 1
            continue
        start = index
        while index < len(quiet) and quiet[index]:
            index += 1
        silence_start, silence_end = start * FRAME_S, index * FRAME_S
        if silence_end - silence_start >= MIN_SILENCE_S:
            cut_start = silence_start + KEEP_MARGIN_S
            cut_end = min(duration_s, silence_end - KEEP_MARGIN_S)
            if cut_start > cursor:
                ranges.append((round(cursor, 3), round(cut_start, 3)))
            cursor = cut_end
    if cursor < duration_s:
        ranges.append((round(cursor, 3), round(duration_s, 3)))
    if sum(end - start for start, end in ranges) < MIN_KEPT_S:
        return [(0.0, duration_s)]
    return ranges


def read_wav_window(wav_path: Path, start_s: float, end_s: float) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wav_file:
        rate = wav_file.getframerate()
        wav_file.setpos(min(wav_file.getnframes(), int(start_s * rate)))
        raw = wav_file.readframes(int((end_s - start_s) * rate))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, rate


def automatic_keep_ranges(wav_path: Path, start_s: float, end_s: float) -> list[tuple[float, float]]:
    samples, rate = read_wav_window(wav_path, start_s, end_s)
    return keep_ranges_from_levels(frame_levels_db(samples, rate), end_s - start_s)
