import hashlib
import json
import logging
import os
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlmodel import Session

from clipper import downloader
from clipper.config import Settings
from clipper.db import Stream, Streamer
from clipper.signals import audio, chat, heatmap, laughter, visual
from clipper.signals.common import signal_length

logger = logging.getLogger(__name__)

SIGNAL_CODE_VERSION = 5
CACHE_FILE_NAME = "signals.npz"
KEY_PREFIX = "key_"
TOP_MOMENT_GAP_S = 30

SignalArrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class SignalGroup:
    names: tuple[str, ...]
    inputs: tuple[Any, ...]
    compute: Callable[[], SignalArrays]


def _file_fingerprint(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "missing"
    details = path.stat()
    return f"{path.name}:{details.st_size}:{details.st_mtime_ns}"


def _cache_key(group: SignalGroup, length: int) -> str:
    payload = json.dumps([SIGNAL_CODE_VERSION, length, group.names, group.inputs], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _facecam_crop(stream: Stream, session: Session) -> dict[str, int] | None:
    if stream.streamer_id is None:
        return None
    streamer = session.get(Streamer, stream.streamer_id)
    return streamer.facecam_crop if streamer else None


def build_signal_groups(
    stream: Stream, settings: Settings, facecam_crop: dict[str, int] | None, length: int
) -> list[SignalGroup]:
    wav_path = Path(stream.wav_path)
    chat_path = _optional_path(stream.chat_path)
    heatmap_path = _optional_path(stream.heatmap_path)
    video_path = downloader.analysis_video_path(stream.video_id)
    keyword_weights = settings.chat_keyword_weights

    def messages() -> list[chat.ChatMessage]:
        return chat.parse_chat(chat_path) if chat_path and chat_path.is_file() else []

    return [
        SignalGroup(
            ("chat_velocity",),
            (_file_fingerprint(chat_path),),
            lambda: {"chat_velocity": chat.chat_velocity(messages(), length)},
        ),
        SignalGroup(
            ("chat_keywords",),
            (_file_fingerprint(chat_path), keyword_weights),
            lambda: {"chat_keywords": chat.chat_keywords(messages(), keyword_weights, length)},
        ),
        SignalGroup(
            ("loudness",),
            (_file_fingerprint(wav_path),),
            lambda: {"loudness": audio.loudness(wav_path, length)},
        ),
        SignalGroup(
            ("laughter", "music"),
            (_file_fingerprint(wav_path),),
            lambda: laughter.laughter_and_music(wav_path, length),
        ),
        SignalGroup(
            ("heatmap",),
            (_file_fingerprint(heatmap_path),),
            lambda: {"heatmap": heatmap.heatmap_signal(heatmap_path, length)},
        ),
        SignalGroup(
            ("facecam_reaction", "gameplay_action"),
            (_file_fingerprint(video_path), facecam_crop),
            lambda: visual.visual_signals(video_path, length, facecam_crop),
        ),
    ]


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        logger.warning("Ignoring unreadable signal cache %s: %s", path, error)
        return {}


def _save_cache(path: Path, contents: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("wb") as cache_file:
        np.savez_compressed(cache_file, **contents)
    os.replace(temporary, path)


def _is_cached(group: SignalGroup, key: str, cache: dict[str, np.ndarray], length: int) -> bool:
    return all(
        name in cache
        and len(cache[name]) == length
        and str(cache.get(f"{KEY_PREFIX}{name}")) == key
        for name in group.names
    )


def _compute_missing(
    groups: list[SignalGroup], cache: dict[str, np.ndarray], length: int, cache_path: Path
) -> None:
    for group in groups:
        key = _cache_key(group, length)
        if _is_cached(group, key, cache, length):
            continue
        started = time.perf_counter()
        computed = group.compute()
        logger.info("%s took %.1f s", ", ".join(group.names), time.perf_counter() - started)
        for name in group.names:
            values = np.asarray(computed[name], dtype=np.float32)
            if values.shape != (length,):
                raise ValueError(f"{name} has shape {values.shape}, expected ({length},)")
            cache[name] = values
            cache[f"{KEY_PREFIX}{name}"] = np.array(key)
        # Saved after each group so an interruption keeps the finished work.
        _save_cache(cache_path, cache)


def extract_signals(
    stream: Stream, session: Session, settings: Settings, force: bool = False
) -> SignalArrays:
    if not stream.wav_path or not Path(stream.wav_path).is_file():
        raise ValueError(f"{stream.video_id} has no audio yet. Run the process command first.")
    if not stream.duration_s:
        raise ValueError(f"{stream.video_id} has no known duration")

    length = signal_length(stream.duration_s)
    cache_path = downloader.vod_directory(stream.video_id) / CACHE_FILE_NAME
    groups = build_signal_groups(stream, settings, _facecam_crop(stream, session), length)
    names = [name for group in groups for name in group.names]
    cache = {} if force else _load_cache(cache_path)

    def action() -> None:
        _compute_missing(groups, cache, length, cache_path)
        stream.signals_path = str(cache_path)

    downloader.run_step(session, stream, "extracting_signals", "signals_done", action)
    return {name: cache[name] for name in names}


def top_moments(
    values: np.ndarray, count: int = 5, min_gap_s: int = TOP_MOMENT_GAP_S
) -> list[tuple[int, float]]:
    moments: list[tuple[int, float]] = []
    for second in np.argsort(values, kind="stable")[::-1]:
        score = float(values[second])
        if score <= 0 or len(moments) == count:
            break
        if all(abs(int(second) - chosen) >= min_gap_s for chosen, _ in moments):
            moments.append((int(second), score))
    return moments


def format_timestamp(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
