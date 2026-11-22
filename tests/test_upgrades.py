import wave
from pathlib import Path

import numpy as np
import pytest

from clipper.editor import deadair
from clipper.signals import chat
from clipper.signals.chat import ChatMessage


def test_requested_flood_counts_far_less_than_varied_reactions() -> None:
    flood = [ChatMessage(100.0 + i * 0.01, "W") for i in range(100)]
    varied = [ChatMessage(500.0 + i * 0.01, f"no way {i}") for i in range(100)]

    counts = chat.damped_counts(flood + varied, 1000)

    assert counts[100:105].sum() == pytest.approx(10.0)
    assert counts[500:505].sum() == pytest.approx(100.0)


def test_flooded_keyword_is_damped() -> None:
    weights = {"W": 1.0, "LOL": 1.0}
    flood = [ChatMessage(100.0, "W") for _ in range(50)]
    varied = [ChatMessage(300.0, "LOL") for _ in range(5)] + [
        ChatMessage(300.0, f"LOL {i}") for i in range(45)
    ]

    signal = chat.chat_keywords(flood + varied, weights, 600)

    assert signal[300] > signal[100] * 2


def levels(pattern: list[tuple[float, float]]) -> np.ndarray:
    frames = []
    for seconds, level in pattern:
        frames.extend([level] * int(round(seconds / deadair.FRAME_S)))
    return np.array(frames)


def test_long_silence_is_cut_with_margins() -> None:
    audio = levels([(10, -20), (3, -60), (12, -20)])

    ranges = deadair.keep_ranges_from_levels(audio, 25.0)

    assert ranges == [(0.0, 10.15), (12.85, 25.0)]


def test_game_sound_in_a_pause_is_kept() -> None:
    assert deadair.keep_ranges_from_levels(levels([(25, -30)]), 25.0) == [(0.0, 25.0)]


def test_short_pause_is_kept() -> None:
    audio = levels([(10, -20), (0.5, -60), (14.5, -20)])

    assert deadair.keep_ranges_from_levels(audio, 25.0) == [(0.0, 25.0)]


def test_cutting_too_much_keeps_the_whole_clip() -> None:
    audio = levels([(5, -20), (15, -60), (5, -20)])

    assert deadair.keep_ranges_from_levels(audio, 25.0) == [(0.0, 25.0)]


def test_real_wav_window_is_measured(tmp_path: Path) -> None:
    rate = 16000
    loud = (np.sin(np.arange(rate * 10) / 5) * 0.3).astype(np.float32)
    silent = np.zeros(rate * 3, dtype=np.float32)
    samples = np.concatenate([loud, silent, loud])
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes((samples * 32767).astype(np.int16).tobytes())

    ranges = deadair.automatic_keep_ranges(path, 0.0, 23.0)

    assert len(ranges) == 2
    assert ranges[0][1] == pytest.approx(10.15, abs=0.11)
