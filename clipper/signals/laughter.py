import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from clipper.signals.common import SAMPLE_RATE, ensure_model, fit_length, load_wav, normalize_signal

LAUGHTER_CLASSES = ("Laughter", "Giggle", "Belly laugh", "Chuckle, chortle")
SCREAM_CLASSES = ("Screaming", "Shout", "Yell")
MUSIC_CLASS = "Music"
YAMNET_WINDOW_SAMPLES = 15600
# A whole number of model windows, so chunk edges do not create padded partial windows.
CHUNK_SAMPLES = YAMNET_WINDOW_SAMPLES * 61
REACTION_SCALE_FLOOR = 0.1


def scores_from_windows(
    windows: Iterable[tuple[float, dict[str, float]]], length: int
) -> dict[str, np.ndarray]:
    reaction = np.zeros(length, dtype=np.float64)
    music = np.zeros(length, dtype=np.float64)
    for time_ms, scores in windows:
        second = int(time_ms // 1000)
        if not 0 <= second < length:
            continue
        reaction_classes = LAUGHTER_CLASSES + SCREAM_CLASSES
        reaction[second] = max(
            reaction[second], max(scores.get(name, 0.0) for name in reaction_classes)
        )
        music[second] = max(music[second], scores.get(MUSIC_CLASS, 0.0))
    return {
        "laughter": normalize_signal(reaction, REACTION_SCALE_FLOOR),
        # Kept as the model's real confidence: Phase 3 uses a fixed copyright-risk threshold,
        # which would be meaningless if every stream were stretched to reach 1.0.
        "music": fit_length(np.clip(music, 0.0, 1.0), length),
    }


def _classify_windows(samples: np.ndarray) -> Iterable[tuple[float, dict[str, float]]]:
    os.environ.setdefault("GLOG_minloglevel", "2")
    from mediapipe.tasks.python import BaseOptions, audio
    from mediapipe.tasks.python.audio.core.audio_task_running_mode import AudioTaskRunningMode
    from mediapipe.tasks.python.components.containers.audio_data import AudioData

    options = audio.AudioClassifierOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model("yamnet.tflite"))),
        running_mode=AudioTaskRunningMode.AUDIO_CLIPS,
        category_allowlist=[*LAUGHTER_CLASSES, *SCREAM_CLASSES, MUSIC_CLASS],
    )
    with audio.AudioClassifier.create_from_options(options) as classifier:
        for start in range(0, len(samples), CHUNK_SAMPLES):
            chunk = samples[start:start + CHUNK_SAMPLES]
            chunk_start_ms = start / SAMPLE_RATE * 1000
            clip = AudioData.create_from_array(chunk, sample_rate=SAMPLE_RATE)
            for result in classifier.classify(clip):
                categories = result.classifications[0].categories
                scores = {category.category_name: category.score for category in categories}
                yield chunk_start_ms + result.timestamp_ms, scores


def laughter_and_music(wav_path: Path, length: int) -> dict[str, np.ndarray]:
    return scores_from_windows(_classify_windows(load_wav(wav_path)), length)
