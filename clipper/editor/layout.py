import json
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from sqlmodel import Session

from clipper import downloader
from clipper.db import Stream, Streamer
from clipper.signals import visual
from clipper.signals.common import signal_length

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
FACECAM_HEIGHT = 640
GAMEPLAY_HEIGHT = OUTPUT_HEIGHT - FACECAM_HEIGHT
REACTION_FACECAM_HEIGHT = 1250
# Small facecams turn to mush when blown up further than this.
MAX_CAMERA_UPSCALE = 2.2
NO_FACECAM_GAMEPLAY_HEIGHT = 1350
CLIP_SAMPLE_FRAMES = 30
# In 640-wide analysis frames, a facecam face is under ~100 px; a full-screen camera face is larger.
LARGE_FACE_WIDTH = 120
STEADY_FACE_DRIFT = 80


class Rect(NamedTuple):
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class LayoutPlan:
    gameplay: Rect
    facecam: Rect | None = None
    fill_screen: bool = False
    facecam_height: int = 640
    reaction: bool = False


@dataclass(frozen=True)
class SegmentPlan:
    """One stretch of a clip between scene changes, with the layout that suits it."""

    start_s: float
    end_s: float
    plan: LayoutPlan


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def _nearest_even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def _crop_to_aspect(area: Rect, aspect: float) -> Rect:
    """Largest centered crop of the area with the given width/height ratio."""
    if area.w / area.h > aspect:
        height = _even(area.h)
        width = min(_nearest_even(height * aspect), _even(area.w))
    else:
        width = _even(area.w)
        height = min(_nearest_even(width / aspect), _even(area.h))
    x = area.x + (area.w - width) // 2
    y = area.y + (area.h - height) // 2
    return Rect(x, y, width, height)


def _clamped_x(center_x: float, width: int, source_width: int) -> int:
    return max(0, min(int(center_x - width / 2), source_width - width))


def capped_panel_height(camera_area: Rect, requested_height: int) -> int:
    """Tallest full-width camera panel, up to the request, that keeps the enlargement within the cap.

    A camera narrower than OUTPUT_WIDTH / MAX_CAMERA_UPSCALE cannot meet the cap at full width,
    so it is shown whole, which is the smallest enlargement possible for it.
    """
    least_upscale = OUTPUT_WIDTH / _even(camera_area.w)
    return min(requested_height, _even(_even(camera_area.h) * max(MAX_CAMERA_UPSCALE, least_upscale)))


def facecam_layout(
    source_width: int, source_height: int, facecam: Rect, facecam_height: int = FACECAM_HEIGHT
) -> LayoutPlan:
    camera_area = Rect(
        max(0, facecam.x), max(0, facecam.y),
        min(facecam.w, source_width - max(0, facecam.x)),
        min(facecam.h, source_height - max(0, facecam.y)),
    )
    facecam_height = capped_panel_height(camera_area, facecam_height)
    gameplay_height = OUTPUT_HEIGHT - facecam_height
    camera_crop = _crop_to_aspect(camera_area, OUTPUT_WIDTH / facecam_height)
    width = min(_even(source_height * OUTPUT_WIDTH / gameplay_height), _even(source_width))
    height = min(_even(width * gameplay_height / OUTPUT_WIDTH), _even(source_height))
    x = _clamped_x(source_width / 2, width, source_width)
    # Slide the crop away from the camera when there is room on the other side.
    if facecam.x + facecam.w / 2 < source_width / 2:
        x = min(max(x, facecam.x + facecam.w), source_width - width)
    elif x + width > facecam.x:
        x = max(min(x, facecam.x - width), 0)
    return LayoutPlan(
        gameplay=Rect(x, (source_height - height) // 2, width, height),
        facecam=camera_crop,
        facecam_height=facecam_height,
    )


def reaction_layout(source_width: int, source_height: int, facecam: Rect) -> LayoutPlan:
    """The streamer's camera gets as much of the screen as it can fill sharply while they react."""
    return replace(facecam_layout(source_width, source_height, facecam, REACTION_FACECAM_HEIGHT), reaction=True)


def with_reactions(
    segments: list[SegmentPlan], reaction_ranges: list[tuple[float, float]], reaction: LayoutPlan | None
) -> list[SegmentPlan]:
    """Split scene segments at reaction boundaries and use the reaction view inside them."""
    if reaction is None or not reaction_ranges:
        return segments
    result: list[SegmentPlan] = []
    for segment in segments:
        bounds = {segment.start_s, segment.end_s}
        for start, end in reaction_ranges:
            bounds.update(time for time in (start, end) if segment.start_s < time < segment.end_s)
        ordered = sorted(bounds)
        for start, end in zip(ordered[:-1], ordered[1:]):
            middle = (start + end) / 2
            reacting = any(low <= middle < high for low, high in reaction_ranges)
            # A full-screen camera scene already shows the streamer, so it is left alone.
            use_reaction = reacting and not segment.plan.fill_screen
            result.append(SegmentPlan(start, end, reaction if use_reaction else segment.plan))
    return result


def plain_layout(source_width: int, source_height: int) -> LayoutPlan:
    aspect = OUTPUT_WIDTH / NO_FACECAM_GAMEPLAY_HEIGHT
    return LayoutPlan(gameplay=_crop_to_aspect(Rect(0, 0, source_width, source_height), aspect))


def camera_layout(source_width: int, source_height: int, face_center_x: float) -> LayoutPlan:
    """Full-screen 9:16 crop that follows the streamer when the stream shows only the camera."""
    width = min(_even(source_height * OUTPUT_WIDTH / OUTPUT_HEIGHT), _even(source_width))
    height = _even(source_height)
    x = _clamped_x(face_center_x, width, source_width)
    return LayoutPlan(gameplay=Rect(x, 0, width, height), fill_screen=True)


def merge_short_segments(cut_times: list[float], duration_s: float, min_length_s: float) -> list[tuple[float, float]]:
    bounds = [0.0]
    for cut in sorted(cut_times):
        if cut - bounds[-1] >= min_length_s and duration_s - cut >= min_length_s:
            bounds.append(cut)
    bounds.append(duration_s)
    return list(zip(bounds[:-1], bounds[1:]))


def _inside(face: visual.Box, area: visual.Box) -> bool:
    center_x, center_y = face.x + face.w / 2, face.y + face.h / 2
    return area.x <= center_x <= area.x + area.w and area.y <= center_y <= area.y + area.h


def choose_segment_layout(
    faces_per_frame: list[list[visual.Box]], facecam: visual.Box | None,
    source_width: int, source_height: int, default: LayoutPlan,
) -> LayoutPlan:
    """Pick a layout from the faces sampled in a segment (640x360 analysis coordinates).

    Game characters also have faces, so the full-screen camera view is only chosen when
    the usual facecam spot is empty and one large face stays put in every sample.
    """
    if facecam is not None and any(_inside(face, facecam) for faces in faces_per_frame for face in faces):
        return default
    large = [
        max(faces, key=lambda box: box.w)
        for faces in faces_per_frame
        if faces and max(box.w for box in faces) >= LARGE_FACE_WIDTH
    ]
    if len(large) < max(2, len(faces_per_frame)):
        return default
    centers = [face.x + face.w / 2 for face in large]
    if max(centers) - min(centers) > STEADY_FACE_DRIFT:
        return default
    scale = source_width / visual.FRAME_WIDTH
    return camera_layout(source_width, source_height, sum(centers) / len(centers) * scale)


def scale_facecam(box: visual.Box, source_width: int) -> Rect:
    scale = source_width / visual.FRAME_WIDTH
    return Rect(int(box.x * scale), int(box.y * scale), int(box.w * scale), int(box.h * scale))


def video_size_and_duration(path: Path) -> tuple[int, int, float]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration", "-of", "json", str(path),
    ]
    probe = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    stream = probe["streams"][0]
    return int(stream["width"]), int(stream["height"]), float(probe["format"]["duration"])


def detect_facecam(clip_path: Path) -> visual.Box | None:
    """Find a face that stays in one place across about 30 frames of a clip."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    _, _, duration_s = video_size_and_duration(clip_path)
    sample_fps = CLIP_SAMPLE_FRAMES / max(duration_s, 1.0)
    frames = visual.read_frames(clip_path, [], f"fps={sample_fps:.4f}")
    return visual.locate_facecam(visual.detect_face_boxes(frames))


def stream_facecam(stream: Stream, session: Session, clip_path: Path) -> visual.Box | None:
    streamer = session.get(Streamer, stream.streamer_id) if stream.streamer_id else None
    if streamer is not None and streamer.facecam_crop:
        return visual.scale_source_crop(streamer.facecam_crop)
    if streamer is not None and streamer.detected_facecam:
        return visual.Box(**streamer.detected_facecam)

    analysis_path = downloader.analysis_video_path(stream.video_id)
    if analysis_path.is_file():
        facecam = visual.detect_facecam(analysis_path, signal_length(stream.duration_s))
    else:
        facecam = detect_facecam(clip_path)
    if streamer is not None and facecam is not None:
        streamer.detected_facecam = facecam._asdict()
        session.add(streamer)
        session.commit()
    return facecam
