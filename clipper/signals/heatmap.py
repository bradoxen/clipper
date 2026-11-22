import json
import math
from pathlib import Path

import numpy as np

from clipper.signals.common import normalize_signal


def expand_heatmap(segments: list[dict[str, float]], length: int) -> np.ndarray:
    values = np.zeros(length, dtype=np.float64)
    for segment in segments:
        start = max(0, math.floor(segment["start_time"]))
        end = min(length, math.ceil(segment["end_time"]))
        if start < end:
            values[start:end] = np.maximum(values[start:end], segment["value"])
    return normalize_signal(values)


def heatmap_signal(path: Path | None, length: int) -> np.ndarray:
    if path is None or not path.is_file():
        return np.zeros(length, dtype=np.float32)
    return expand_heatmap(json.loads(path.read_text(encoding="utf-8")), length)
