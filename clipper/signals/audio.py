from pathlib import Path

import numpy as np

from clipper.signals.common import SAMPLE_RATE, fit_length, load_wav, zscore_signal

BASELINE_WINDOW_S = 300


def loudness_from_samples(samples: np.ndarray, length: int) -> np.ndarray:
    import librosa  # Imported here because it adds seconds to every command's startup.

    rms = librosa.feature.rms(
        y=samples, frame_length=SAMPLE_RATE, hop_length=SAMPLE_RATE, center=False
    )[0]
    decibels = librosa.amplitude_to_db(rms, ref=1.0, amin=1e-5, top_db=None)
    fitted = fit_length(decibels, length).astype(np.float64)
    if len(decibels) < length:
        fitted[len(decibels):] = float(decibels.min()) if len(decibels) else -100.0
    return zscore_signal(fitted, BASELINE_WINDOW_S)


def loudness(wav_path: Path, length: int) -> np.ndarray:
    return loudness_from_samples(load_wav(wav_path), length)
