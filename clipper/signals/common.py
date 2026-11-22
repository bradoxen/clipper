import hashlib
import math
import os
import wave
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.ndimage import uniform_filter1d

from clipper import downloader

MODELS_DIR = downloader.DATA_DIR / "models"
SAMPLE_RATE = 16000
ROBUST_PERCENTILE = 99.0
# Everyday noise reaches about 3, so only a real spike may count as full strength.
ZSCORE_SCALE_FLOOR = 4.0
MODEL_DOWNLOAD_TIMEOUT_S = 120

MODEL_SOURCES = {
    "yamnet.tflite": (
        "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite",
        "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf",
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
}


def signal_length(duration_s: float) -> int:
    return max(1, math.ceil(duration_s))


def fit_length(values: np.ndarray, length: int) -> np.ndarray:
    fitted = np.zeros(length, dtype=np.float32)
    count = min(length, len(values))
    fitted[:count] = values[:count]
    return fitted


def normalize_signal(values: np.ndarray, scale_floor: float = 0.0) -> np.ndarray:
    """Scale to 0-1, treating the 99th percentile as full strength."""
    cleaned = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    cleaned = np.clip(cleaned, 0.0, None)
    scale = float(np.percentile(cleaned, ROBUST_PERCENTILE)) if cleaned.size else 0.0
    if scale <= 0.0 and cleaned.size:
        # Rare spikes can leave the percentile at zero even though the signal has events.
        scale = float(cleaned.max())
    scale = max(scale, scale_floor)
    if scale <= 0.0:
        return np.zeros(cleaned.shape, dtype=np.float32)
    return np.clip(cleaned / scale, 0.0, 1.0).astype(np.float32)


def smooth(values: np.ndarray, window_s: int) -> np.ndarray:
    return uniform_filter1d(np.asarray(values, dtype=np.float64), size=window_s, mode="nearest")


def positive_rolling_zscore(values: np.ndarray, window_s: int) -> np.ndarray:
    """How far each second rises above its surrounding baseline; drops become 0."""
    series = np.nan_to_num(np.asarray(values, dtype=np.float64))
    mean = uniform_filter1d(series, size=window_s, mode="nearest")
    variance = uniform_filter1d(series**2, size=window_s, mode="nearest") - mean**2
    deviation = np.sqrt(np.clip(variance, 0.0, None))
    # Without a floor, tiny wobbles in a flat stretch would look like huge spikes.
    floor = max(float(np.median(deviation)) * 0.5, 1e-6)
    return np.clip((series - mean) / np.maximum(deviation, floor), 0.0, None)


def zscore_signal(values: np.ndarray, window_s: int) -> np.ndarray:
    return normalize_signal(positive_rolling_zscore(values, window_s), ZSCORE_SCALE_FLOOR)


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getframerate() != SAMPLE_RATE or wav_file.getnchannels() != 1:
            raise ValueError(f"{path} must be {SAMPLE_RATE} Hz mono")
        if wav_file.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit audio")
        raw = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def ensure_model(name: str) -> Path:
    url, expected_sha256 = MODEL_SOURCES[name]
    path = MODELS_DIR / name
    if path.is_file():
        return path

    def download() -> bytes:
        with urlopen(url, timeout=MODEL_DOWNLOAD_TIMEOUT_S) as response:
            return response.read()

    data = downloader.with_retries(download, f"Downloading model {name}")
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise RuntimeError(f"Downloaded model {name} failed its integrity check")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{name}.part")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return path
