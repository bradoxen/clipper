"""Follow the streamer's real reaction: how long it lasts and where the Short should end."""

import logging
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sqlmodel import Session

from clipper.db import Candidate, Stream
from clipper.editor import layout
from clipper.signals import audio, visual
from clipper.signals.common import SAMPLE_RATE, signal_length

logger = logging.getLogger(__name__)

REACTION_SIGNAL_NAMES = ("facecam_reaction", "loudness")
REACTION_THRESHOLD_SHARE = 0.35
# Signals are 0-1; one that barely rises inside the reaction says nothing about when it ends.
MIN_REACTION_PEAK = 0.3
MAX_REACTION_EXTENSION_S = 6.0
END_AFTER_REACTION_S = 0.7
MIN_CLIP_LENGTH_S = 10.0
CLIP_SIGNALS_SUFFIX = ".signals.npz"


@dataclass(frozen=True)
class SecondSignals:
    """Per-second signals where index k covers origin_s + k to origin_s + k + 1 of the stream."""

    origin_s: float
    arrays: dict[str, np.ndarray]


def extend_reaction_end(
    start_s: float, end_s: float, signals: Sequence[np.ndarray], limit_s: float
) -> float:
    """Push a reaction's end forward while any signal stays above a share of its peak in the reaction."""
    first, last = max(0, int(start_s)), math.ceil(end_s)
    thresholds = []
    for values in signals:
        inside = np.nan_to_num(np.asarray(values[first:last], dtype=np.float64))
        peak = float(inside.max()) if inside.size else 0.0
        if peak >= MIN_REACTION_PEAK:
            thresholds.append((values, REACTION_THRESHOLD_SHARE * peak))
    stop = min(limit_s, end_s + MAX_REACTION_EXTENSION_S)
    new_end = end_s
    second = max(0, int(end_s))
    while second < stop and any(second < len(values) and values[second] >= low for values, low in thresholds):
        second += 1
        new_end = max(new_end, min(float(second), stop))
    return new_end


def _merge_overlapping(ranges: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def follow_reactions(
    reaction_ranges: Sequence[tuple[float, float]], signals: SecondSignals,
    clip_start_s: float, limit_s: float,
) -> list[tuple[float, float]]:
    """Extend each reaction range (seconds from clip_start_s) for as long as the reaction lasts."""
    shift = clip_start_s - signals.origin_s
    arrays = [signals.arrays[name] for name in REACTION_SIGNAL_NAMES if name in signals.arrays]
    extended = [
        (start, round(extend_reaction_end(start + shift, end + shift, arrays, limit_s + shift) - shift, 3))
        for start, end in reaction_ranges
    ]
    return _merge_overlapping(extended)


def clip_end_after_reactions(
    reaction_ranges: Sequence[tuple[float, float]], duration_s: float, limit_s: float,
    payoff_s: float | None = None,
) -> float:
    """End shortly after the last reaction, so the Short cuts on the reaction instead of calm footage.

    The clip is never cut before the payoff or below the minimum length, and never runs past limit_s.
    """
    if not reaction_ranges:
        return duration_s
    end = max(range_end for _start, range_end in reaction_ranges) + END_AFTER_REACTION_S
    payoff_end = payoff_s + END_AFTER_REACTION_S if payoff_s is not None else 0.0
    shortest = min(duration_s, max(MIN_CLIP_LENGTH_S, payoff_end))
    return round(min(limit_s, max(end, shortest)), 3)


def finish_word(end_s: float, words: Sequence[tuple[float, float]], limit_s: float) -> float:
    """Move a cut that lands inside a spoken word to the end of that word."""
    for start, word_end in words:
        if start < end_s < word_end:
            return round(min(limit_s, word_end), 3)
    return end_s


def clip_ranges(ranges: Sequence[tuple[float, float]], duration_s: float) -> list[tuple[float, float]]:
    return [(start, min(end, duration_s)) for start, end in ranges if start < duration_s]


def fit_keep_ranges(
    ranges: Sequence[tuple[float, float]], judged_duration_s: float, duration_s: float
) -> list[tuple[float, float]]:
    """Fit the judge's keep ranges to a new clip length; a longer clip keeps its extra reaction."""
    fitted = clip_ranges(ranges, duration_s)
    if fitted and duration_s > judged_duration_s:
        fitted[-1] = (fitted[-1][0], duration_s)
    return fitted


def _stream_signal_arrays(stream: Stream) -> dict[str, np.ndarray]:
    if not stream.signals_path or not Path(stream.signals_path).is_file():
        return {}
    with np.load(stream.signals_path, allow_pickle=False) as saved:
        return {name: saved[name] for name in REACTION_SIGNAL_NAMES if name in saved.files}


def clip_audio_samples(clip_path: Path) -> np.ndarray:
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(clip_path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _source_crop(box: visual.Box) -> dict[str, int]:
    """Analysis-frame box to the 1920-wide coordinates that configured facecam crops use."""
    scale = visual.SOURCE_WIDTH / visual.FRAME_WIDTH
    return {"x": round(box.x * scale), "y": round(box.y * scale), "w": round(box.w * scale), "h": round(box.h * scale)}


def compute_clip_signals(clip_path: Path, facecam: visual.Box | None) -> dict[str, np.ndarray]:
    _, _, duration_s = layout.video_size_and_duration(clip_path)
    length = signal_length(duration_s)
    samples = clip_audio_samples(clip_path)
    loudness = (
        audio.loudness_from_samples(samples, length) if samples.size >= SAMPLE_RATE
        else np.zeros(length, dtype=np.float32)
    )
    if facecam is None:
        reaction = np.zeros(length, dtype=np.float32)
    else:
        reaction = visual.visual_signals(clip_path, length, _source_crop(facecam))["facecam_reaction"]
    return {"facecam_reaction": reaction, "loudness": loudness}


def _clip_signal_arrays(candidate: Candidate, stream: Stream, session: Session) -> dict[str, np.ndarray]:
    clip_path = Path(candidate.raw_clip_path)
    cache_path = clip_path.with_suffix(CLIP_SIGNALS_SUFFIX)
    if cache_path.is_file() and cache_path.stat().st_mtime_ns >= clip_path.stat().st_mtime_ns:
        with np.load(cache_path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    try:
        arrays = compute_clip_signals(clip_path, layout.stream_facecam(stream, session, clip_path))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        logger.warning("Could not measure the reaction in %s: %s", clip_path, error)
        return {}
    np.savez(cache_path, **arrays)
    return arrays


def load_reaction_signals(candidate: Candidate, stream: Stream, session: Session) -> SecondSignals:
    """The stream's saved signals, or ones measured from the clip file when the stream has none."""
    arrays = _stream_signal_arrays(stream)
    if arrays:
        return SecondSignals(0.0, arrays)
    if not candidate.raw_clip_path or candidate.clip_start_s is None or not Path(candidate.raw_clip_path).is_file():
        return SecondSignals(0.0, {})
    return SecondSignals(float(candidate.clip_start_s), _clip_signal_arrays(candidate, stream, session))
