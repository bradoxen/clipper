import logging
import os
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.ndimage import binary_dilation, median_filter

from clipper.signals.common import ensure_model, fit_length, smooth, zscore_signal

logger = logging.getLogger(__name__)

FRAME_WIDTH = 640
FRAME_HEIGHT = 360
FRAME_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3
SOURCE_WIDTH = 1920
SAMPLE_FRAME_COUNT = 90
MIN_SAMPLE_FRAMES = 10
MIN_FACECAM_FRAME_SHARE = 0.35
FACECAM_CLUSTER_RADIUS = 64
FACECAM_PADDING = 0.5
# Facecams are small at 360p, and locate_facecam already filters out stray detections.
FACE_DETECTION_CONFIDENCE = 0.3
FACE_CROP_WIDTH = 384
OVERLAY_HEIGHT_FACTOR = 2.5
SMOOTHING_WINDOW_S = 3
BASELINE_WINDOW_S = 300
NOISE_CUTOFF = 0.5
MOVEMENT_WEIGHT = 0.8
SUSTAINED_WINDOW_S = 5
SCENE_CUT_CORRELATION = 0.6
SCENE_CUT_MARGIN_S = 2
HISTOGRAM_BINS = 32
EXPRESSION_WEIGHTS = {
    "jawOpen": 0.35,
    "mouthSmileLeft": 0.125,
    "mouthSmileRight": 0.125,
    "eyeWideLeft": 0.1,
    "eyeWideRight": 0.1,
    "browInnerUp": 0.2,
}


class Box(NamedTuple):
    x: int
    y: int
    w: int
    h: int


def scale_source_crop(crop: dict[str, int]) -> Box:
    scale = FRAME_WIDTH / SOURCE_WIDTH
    return _clamp_box(
        crop["x"] * scale, crop["y"] * scale,
        (crop["x"] + crop["w"]) * scale, (crop["y"] + crop["h"]) * scale,
    )


def _clamp_box(left: float, top: float, right: float, bottom: float) -> Box:
    x = int(max(0, left))
    y = int(max(0, top))
    return Box(x, y, int(min(FRAME_WIDTH, right)) - x, int(min(FRAME_HEIGHT, bottom)) - y)


def locate_facecam(detections_per_frame: Sequence[Sequence[Box]]) -> Box | None:
    """Find the face that keeps returning to one spot; in-game faces move around."""
    frame_count = len(detections_per_frame)
    detections = [
        (index, box) for index, boxes in enumerate(detections_per_frame) for box in boxes
    ]
    if frame_count < MIN_SAMPLE_FRAMES or not detections:
        return None

    centers = np.array([(b.x + b.w / 2, b.y + b.h / 2) for _, b in detections], dtype=float)
    frames = np.array([index for index, _ in detections])
    best_members: np.ndarray | None = None
    best_frame_count = 0
    for center in centers:
        members = np.linalg.norm(centers - center, axis=1) <= FACECAM_CLUSTER_RADIUS
        member_frames = len(np.unique(frames[members]))
        if member_frames > best_frame_count:
            best_frame_count = member_frames
            best_members = members
    if best_members is None or best_frame_count / frame_count < MIN_FACECAM_FRAME_SHARE:
        return None

    boxes = [box for (_, box), keep in zip(detections, best_members) if keep]
    padding = float(np.median([box.w for box in boxes])) * FACECAM_PADDING
    return _clamp_box(
        min(box.x for box in boxes) - padding,
        min(box.y for box in boxes) - padding,
        max(box.x + box.w for box in boxes) + padding,
        max(box.y + box.h for box in boxes) + padding,
    )


def gameplay_mask(facecam: Box | None) -> np.ndarray:
    mask = np.ones((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
    if facecam is not None:
        # Streamers often stack scrolling chat under the camera, which is not game action.
        bottom = facecam.y + int(facecam.h * OVERLAY_HEIGHT_FACTOR)
        mask[facecam.y:bottom, facecam.x:facecam.x + facecam.w] = False
    return mask


def expression_score(blendshapes: dict[str, float]) -> float:
    return sum(weight * blendshapes.get(name, 0.0) for name, weight in EXPRESSION_WEIGHTS.items())


def fill_missing(values: np.ndarray) -> np.ndarray:
    known = np.flatnonzero(~np.isnan(values))
    if known.size == 0:
        return np.zeros_like(values)
    return np.interp(np.arange(len(values)), known, values[known])


def remove_scene_cuts(motion: np.ndarray, scene_cuts: np.ndarray) -> np.ndarray:
    """Replace motion around window or scene switches with the motion on either side."""
    near_cut = binary_dilation(scene_cuts, iterations=SCENE_CUT_MARGIN_S)
    cleaned = np.asarray(motion, dtype=np.float64).copy()
    cleaned[near_cut] = np.nan
    return fill_missing(cleaned)


def combine_visual_features(
    expression: np.ndarray, head_motion: np.ndarray, camera_motion: np.ndarray, game_motion: np.ndarray
) -> dict[str, np.ndarray]:
    def spike(values: np.ndarray) -> np.ndarray:
        strength = zscore_signal(smooth(values, SMOOTHING_WINDOW_S), BASELINE_WINDOW_S)
        # Visual features are noisy at one frame per second, so ignore the lower half.
        return np.clip((strength - NOISE_CUTOFF) / (1.0 - NOISE_CUTOFF), 0.0, 1.0)

    def sustained(values: np.ndarray) -> np.ndarray:
        # Switching windows or scenes changes the picture for one second; real action lasts.
        return median_filter(values, size=SUSTAINED_WINDOW_S, mode="nearest")

    # A big face or a big body movement is enough; weak noise in several must not add up.
    reaction = np.maximum.reduce(
        [
            spike(fill_missing(expression)),
            MOVEMENT_WEIGHT * spike(sustained(np.nan_to_num(head_motion))),
            MOVEMENT_WEIGHT * spike(sustained(camera_motion)),
        ]
    )
    return {
        "facecam_reaction": reaction.astype(np.float32),
        "gameplay_action": spike(sustained(game_motion)).astype(np.float32),
    }


def read_frames(video_path: Path, input_args: list[str], rate_filter: str) -> Iterator[np.ndarray]:
    video_filter = (
        f"{rate_filter},scale={FRAME_WIDTH}:{FRAME_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={FRAME_WIDTH}:{FRAME_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    )
    command = [
        "ffmpeg", "-nostdin", "-v", "error", *input_args, "-i", str(video_path),
        "-an", "-vf", video_filter, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            raw = process.stdout.read(FRAME_BYTES)
            if len(raw) < FRAME_BYTES:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def _to_image(frame: np.ndarray) -> Any:
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(frame, copy=True))


def detect_facecam(video_path: Path, length: int) -> Box | None:
    interval_s = max(1, length // SAMPLE_FRAME_COUNT)
    frames = read_frames(video_path, ["-skip_frame", "nokey"], f"fps=1/{interval_s}")
    return locate_facecam(detect_face_boxes(frames))


def detect_face_boxes(frames: Iterable[np.ndarray]) -> list[list[Box]]:
    os.environ.setdefault("GLOG_minloglevel", "2")
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model("blaze_face_short_range.tflite"))),
        min_detection_confidence=FACE_DETECTION_CONFIDENCE,
    )
    detections: list[list[Box]] = []
    with vision.FaceDetector.create_from_options(options) as detector:
        for frame in frames:
            result = detector.detect(_to_image(frame))
            detections.append(
                [
                    Box(
                        d.bounding_box.origin_x, d.bounding_box.origin_y,
                        d.bounding_box.width, d.bounding_box.height,
                    )
                    for d in result.detections
                ]
            )
    return detections


def _face_features(landmarker: Any, crop: np.ndarray) -> tuple[float, tuple[float, float, float] | None]:
    import cv2

    height = max(1, round(crop.shape[0] * FACE_CROP_WIDTH / crop.shape[1]))
    enlarged = cv2.resize(crop, (FACE_CROP_WIDTH, height), interpolation=cv2.INTER_CUBIC)
    result = landmarker.detect(_to_image(enlarged))
    if not result.face_blendshapes or not result.face_landmarks:
        return float("nan"), None
    blendshapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
    landmarks = result.face_landmarks[0]
    face_width = max(point.x for point in landmarks) - min(point.x for point in landmarks)
    nose = landmarks[1]
    return expression_score(blendshapes), (nose.x, nose.y, max(face_width, 1e-3))


def visual_signals(
    video_path: Path, length: int, configured_crop: dict[str, int] | None
) -> dict[str, np.ndarray]:
    empty = np.zeros(length, dtype=np.float32)
    if not video_path.is_file():
        logger.warning("No analysis video at %s; visual signals are empty", video_path)
        return {"facecam_reaction": empty, "gameplay_action": empty.copy()}

    os.environ.setdefault("GLOG_minloglevel", "2")
    import cv2
    from mediapipe.tasks.python import BaseOptions, vision

    facecam = scale_source_crop(configured_crop) if configured_crop else detect_facecam(video_path, length)
    logger.info("Facecam area in the analysis video: %s", facecam)
    mask = gameplay_mask(facecam)
    expression = np.full(length, np.nan)
    head_motion = np.full(length, np.nan)
    camera_motion = np.zeros(length)
    game_motion = np.zeros(length)
    scene_cuts = np.zeros(length, dtype=bool)
    mask_image = mask.astype(np.uint8) * 255
    previous_gray: np.ndarray | None = None
    previous_histogram: np.ndarray | None = None
    previous_nose: tuple[float, float, float] | None = None
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model("face_landmarker.task"))),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for second, frame in enumerate(read_frames(video_path, [], "fps=1")):
            if second >= length:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            histogram = cv2.calcHist([gray], [0], mask_image, [HISTOGRAM_BINS], [0, 256])
            if previous_histogram is not None:
                similarity = cv2.compareHist(previous_histogram, histogram, cv2.HISTCMP_CORREL)
                scene_cuts[second] = similarity < SCENE_CUT_CORRELATION
            previous_histogram = histogram
            if previous_gray is not None:
                difference = cv2.absdiff(gray, previous_gray)
                game_motion[second] = float(difference[mask].mean())
                if facecam is not None:
                    area = difference[facecam.y:facecam.y + facecam.h, facecam.x:facecam.x + facecam.w]
                    camera_motion[second] = float(area.mean())
            previous_gray = gray

            if facecam is None:
                continue
            crop = frame[facecam.y:facecam.y + facecam.h, facecam.x:facecam.x + facecam.w]
            expression[second], nose = _face_features(landmarker, crop)
            if nose is not None and previous_nose is not None:
                head_motion[second] = np.hypot(nose[0] - previous_nose[0], nose[1] - previous_nose[1]) / nose[2]
            previous_nose = nose or previous_nose

    logger.info("Scene or window switches found: %d", int(scene_cuts.sum()))
    signals = combine_visual_features(
        expression,
        head_motion,
        remove_scene_cuts(camera_motion, scene_cuts),
        remove_scene_cuts(game_motion, scene_cuts),
    )
    if facecam is None:
        signals["facecam_reaction"] = empty
    return {name: fit_length(values, length) for name, values in signals.items()}
