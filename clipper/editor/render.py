import json
import logging
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlmodel import Session
from yt_dlp.utils import DownloadError

from clipper import detector, downloader
from clipper.db import Candidate, CandidateStatus, Stream, Streamer
from clipper.editor import captions, deadair, layout, reaction
from clipper.editor.layout import LayoutPlan, Rect
from clipper.signals import visual

logger = logging.getLogger(__name__)

RENDERS_DIR = downloader.DATA_DIR / "renders"
OUTPUT_FPS = 30
PREVIEW_POSITIONS = (0.15, 0.5, 0.85)
SCENE_SAMPLE_FPS = 2
FACE_SAMPLES_PER_SEGMENT = 3
MIN_SCENE_LENGTH_S = 1.5
# Measured viral Shorts sit around -6 to -11 LUFS, louder than YouTube's usual -14 target.
TARGET_LUFS = -11
BLACK_TAIL_TOLERANCE_S = 0.15
BLACK_TAIL_GRACE_S = 0.1
BLACK_TAIL_MIN_KEEP_S = 8.0
FLASH_OPACITY = 0.6
FLASH_DURATION_S = 0.12
RENDERABLE_STATUSES = (CandidateStatus.ai_passed, CandidateStatus.rendered, CandidateStatus.approved)


def _crop_filter(rect: Rect) -> str:
    return f"crop={rect.w}:{rect.h}:{rect.x}:{rect.y}"


def _segment_filter(source: str, plan: LayoutPlan, name: str) -> str:
    width, height = layout.OUTPUT_WIDTH, layout.OUTPUT_HEIGHT
    finish = f"fps={OUTPUT_FPS},format=yuv420p,setsar=1[{name}]"
    if plan.fill_screen:
        return f"{source}{_crop_filter(plan.gameplay)},scale={width}:{height},{finish}"
    if plan.facecam is not None:
        # Facecams are often small, so the enlarged camera gets a sharper scaler and light sharpening.
        return (
            f"{source}split=2[{name}_cam_in][{name}_game_in];"
            f"[{name}_cam_in]{_crop_filter(plan.facecam)},"
            f"scale={width}:{plan.facecam_height}:flags=lanczos,unsharp=5:5:0.6[{name}_cam];"
            f"[{name}_game_in]{_crop_filter(plan.gameplay)},"
            f"scale={width}:{height - plan.facecam_height}[{name}_game];"
            f"[{name}_cam][{name}_game]vstack=inputs=2,{finish}"
        )
    return (
        f"{source}split=2[{name}_bg_in][{name}_game_in];"
        f"[{name}_bg_in]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},boxblur=24:2[{name}_bg];"
        f"[{name}_game_in]{_crop_filter(plan.gameplay)},"
        f"scale={width}:{layout.NO_FACECAM_GAMEPLAY_HEIGHT}[{name}_game];"
        f"[{name}_bg][{name}_game]overlay=(W-w)/2:(H-h)/2,{finish}"
    )


def build_filter(segments: Sequence[layout.SegmentPlan]) -> str:
    """Each scene gets its own layout, then the scenes are joined back together."""
    if len(segments) == 1:
        return _segment_filter("[0:v]", segments[0].plan, "video")
    parts = [f"[0:v]split={len(segments)}" + "".join(f"[in{index}]" for index in range(len(segments)))]
    for index, segment in enumerate(segments):
        trimmed = f"[in{index}]trim={segment.start_s:.3f}:{segment.end_s:.3f},setpts=PTS-STARTPTS,"
        parts.append(_segment_filter(trimmed, segment.plan, f"seg{index}"))
    joined = "".join(f"[seg{index}]" for index in range(len(segments)))
    parts.append(f"{joined}concat=n={len(segments)}:v=1:a=0[video]")
    return ";".join(parts)


def scene_cut_times(clip_path: Path, offset_s: float, duration_s: float) -> list[float]:
    import cv2

    frames = visual.read_frames(
        clip_path, ["-ss", f"{offset_s:.3f}", "-t", f"{duration_s:.3f}"], f"fps={SCENE_SAMPLE_FPS}"
    )
    cuts = []
    previous = None
    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [visual.HISTOGRAM_BINS], [0, 256])
        if previous is not None:
            if cv2.compareHist(previous, histogram, cv2.HISTCMP_CORREL) < visual.SCENE_CUT_CORRELATION:
                cuts.append(index / SCENE_SAMPLE_FPS)
        previous = histogram
    return cuts


def _faces_in_segment(
    clip_path: Path, offset_s: float, start_s: float, end_s: float
) -> list[list[visual.Box]]:
    length = end_s - start_s
    frames = visual.read_frames(
        clip_path,
        ["-ss", f"{offset_s + start_s + length * 0.1:.3f}", "-t", f"{length * 0.8:.3f}"],
        f"fps={FACE_SAMPLES_PER_SEGMENT / max(length * 0.8, 0.1):.4f}",
    )
    return visual.detect_face_boxes(frames)


def plan_segments(
    stream: Stream, session: Session, clip_path: Path, offset_s: float, duration_s: float,
    reaction_ranges: Sequence[tuple[float, float]] = (),
) -> list[layout.SegmentPlan]:
    width, height, _ = layout.video_size_and_duration(clip_path)
    facecam = layout.stream_facecam(stream, session, clip_path)
    reaction = None
    if facecam is None:
        default = layout.plain_layout(width, height)
    else:
        source_facecam = layout.scale_facecam(facecam, width)
        default = layout.facecam_layout(width, height, source_facecam)
        reaction = layout.reaction_layout(width, height, source_facecam)
    ranges = layout.merge_short_segments(
        scene_cut_times(clip_path, offset_s, duration_s), duration_s, MIN_SCENE_LENGTH_S
    )
    segments = [
        layout.SegmentPlan(
            start, end,
            layout.choose_segment_layout(
                _faces_in_segment(clip_path, offset_s, start, end), facecam, width, height, default
            ),
        )
        for start, end in ranges
    ]
    return layout.with_reactions(segments, list(reaction_ranges), reaction)


def _run_ffmpeg(arguments: list[str]) -> None:
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", *arguments]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-800:]}")


def black_tail_start(blackdetect_log: str, duration_s: float) -> float | None:
    """Where a black stretch that runs to the end of the video begins, if there is one."""
    tail = None
    for match in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", blackdetect_log):
        start, end = float(match.group(1)), float(match.group(2))
        if end >= duration_s - BLACK_TAIL_TOLERANCE_S:
            tail = start
    return tail


def trim_black_tail(video_path: Path, duration_s: float) -> float:
    """Loading screens after a death or arrest leave the game area black; a Short must end on the action.

    Only the lower half is checked, because the facecam above it keeps showing during loading.
    """
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(video_path),
        "-vf", "crop=iw:ih/2:0:ih/2,blackdetect=d=0.2:pix_th=0.08:pic_th=0.95", "-an", "-f", "null", "-",
    ]
    log = subprocess.run(command, capture_output=True, text=True, errors="replace").stderr
    start = black_tail_start(log, duration_s)
    if start is None or start < BLACK_TAIL_MIN_KEEP_S:
        return duration_s
    new_duration = round(start + BLACK_TAIL_GRACE_S, 3)
    temporary = video_path.with_name(f"{video_path.stem}.trim.mp4")
    _run_ffmpeg(
        ["-i", str(video_path), "-t", f"{new_duration:.3f}", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(temporary)]
    )
    os.replace(temporary, video_path)
    return new_duration


def _save_previews(video_path: Path, candidate_id: int, duration_s: float) -> None:
    folder = RENDERS_DIR / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    for number, position in enumerate(PREVIEW_POSITIONS, start=1):
        _run_ffmpeg(
            ["-ss", f"{duration_s * position:.3f}", "-i", str(video_path), "-frames:v", "1",
             "-q:v", "3", str(folder / f"{candidate_id}_{number}.jpg")]
        )


@dataclass(frozen=True)
class RenderTiming:
    """How long the Short runs and where the reactions are, in seconds from candidate.start_s."""

    duration_s: float
    reaction_ranges: list[tuple[float, float]]
    signals: reaction.SecondSignals


def render_timing(candidate: Candidate, stream: Stream, session: Session) -> RenderTiming:
    """Follow each reaction to its real end, then end the clip just after the last one."""
    judgement = load_judgement(candidate)
    duration_s = candidate.end_s - candidate.start_s
    signals = reaction.load_reaction_signals(candidate, stream, session)
    ranges = [(float(start), float(end)) for start, end in judgement.get("reaction_ranges", [])]
    if not ranges:
        return RenderTiming(duration_s, ranges, signals)
    clip_end_s = candidate.clip_end_s if candidate.clip_end_s is not None else candidate.end_s
    limit_s = max(duration_s, clip_end_s - candidate.start_s)
    extended = reaction.follow_reactions(ranges, signals, candidate.start_s, limit_s)
    payoff = judgement.get("payoff_s")
    end_s = reaction.clip_end_after_reactions(
        extended, duration_s, limit_s, float(payoff) if payoff is not None else None
    )
    clip_offset_s = candidate.start_s - (candidate.clip_start_s or candidate.start_s)
    word_spans = [
        (float(word["start"]) - clip_offset_s, float(word["end"]) - clip_offset_s) for word in _load_words(candidate)
    ]
    end_s = reaction.finish_word(end_s, word_spans, limit_s)
    return RenderTiming(end_s, reaction.clip_ranges(extended, end_s), signals)


def render_base(
    candidate: Candidate, stream: Stream, session: Session, timing: RenderTiming | None = None
) -> Path:
    if candidate.status not in RENDERABLE_STATUSES:
        raise ValueError(f"Clip {candidate.id} has not passed the AI judge")
    timing = timing or render_timing(candidate, stream, session)
    clip_path = Path(candidate.raw_clip_path)
    offset_s = candidate.start_s - candidate.clip_start_s
    duration_s = timing.duration_s
    segments = plan_segments(stream, session, clip_path, offset_s, duration_s, timing.reaction_ranges)
    _save_segment_plan(candidate, segments)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    output = RENDERS_DIR / f"{candidate.id}_base.mp4"
    temporary = RENDERS_DIR / f"{candidate.id}_base.tmp.mp4"
    _run_ffmpeg(
        [
            "-ss", f"{offset_s:.3f}", "-i", str(clip_path), "-t", f"{duration_s:.3f}",
            "-filter_complex", build_filter(segments), "-map", "[video]", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(temporary),
        ]
    )
    os.replace(temporary, output)
    _save_previews(output, candidate.id, duration_s)
    candidate.base_render_path = str(output)
    session.add(candidate)
    session.commit()
    return output


def _segment_plan_path(candidate: Candidate) -> Path:
    return RENDERS_DIR / f"{candidate.id}_layout.json"


def _save_segment_plan(candidate: Candidate, segments: Sequence[layout.SegmentPlan]) -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    saved = [
        {
            "start_s": segment.start_s, "end_s": segment.end_s, "kind": layout_kind(segment.plan),
            "seam_y": segment.plan.facecam_height,
        }
        for segment in segments
    ]
    _segment_plan_path(candidate).write_text(json.dumps(saved), encoding="utf-8")


def layout_kind(plan: LayoutPlan) -> str:
    if plan.fill_screen:
        return "camera"
    if plan.facecam is None:
        return "gameplay"
    return "reaction" if plan.reaction else "facecam"


CAPTION_HEIGHT_BY_LAYOUT = {
    "facecam": layout.FACECAM_HEIGHT,
    "reaction": layout.REACTION_FACECAM_HEIGHT,
    "camera": captions.LOWER_THIRD_Y,
    "gameplay": captions.CENTER_Y,
}


def caption_height_at(saved_segments: Sequence[dict[str, Any]], time_s: float) -> int:
    """Captions sit on the seam between camera and game, where viral clips put them."""
    for segment in saved_segments:
        if segment["start_s"] <= time_s < segment["end_s"]:
            if segment["kind"] in ("facecam", "reaction") and "seam_y" in segment:
                return int(segment["seam_y"])
            return CAPTION_HEIGHT_BY_LAYOUT[segment["kind"]]
    return captions.CENTER_Y


def load_judgement(candidate: Candidate) -> dict[str, Any]:
    path = Path(candidate.raw_clip_path).with_suffix(".judgement.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def shift_judgement_times(judgement: dict[str, Any], shift_s: float) -> dict[str, Any]:
    """Keep the judge's timings on the same moments after the clip start moves by shift_s.

    The judge stores times as seconds from the clip start, so a later start means earlier times.
    Anything that ends up before the new start is dropped, and ranges are clipped to it.
    """
    shifted = dict(judgement)

    def move_ranges(ranges: list[list[float]]) -> list[list[float]]:
        moved = [[round(start - shift_s, 3), round(end - shift_s, 3)] for start, end in ranges]
        return [[max(0.0, start), end] for start, end in moved if end > 0]

    def move_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        moved = [{**line, "at_s": round(float(line["at_s"]) - shift_s, 3)} for line in lines]
        return [line for line in moved if line["at_s"] >= 0]

    for key in ("reaction_ranges", "keep_ranges"):
        if key in shifted:
            shifted[key] = move_ranges(shifted[key])
    for key in ("action_captions", "story_cards", "narration"):
        if key in shifted:
            shifted[key] = move_lines(shifted[key])
    if shifted.get("payoff_s") is not None:
        payoff = round(float(shifted["payoff_s"]) - shift_s, 3)
        shifted["payoff_s"] = payoff if payoff >= 0 else None
    return shifted


def apply_start_shift(candidate: Candidate, shift_s: float) -> None:
    """Rewrite the saved judgement after a retrim moved the clip start."""
    path = Path(candidate.raw_clip_path).with_suffix(".judgement.json")
    if shift_s == 0 or not path.is_file():
        return
    judgement = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps(shift_judgement_times(judgement, shift_s), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_words(candidate: Candidate) -> list[dict[str, Any]]:
    if not candidate.words_path or not Path(candidate.words_path).is_file():
        return []
    return json.loads(Path(candidate.words_path).read_text(encoding="utf-8"))["words"]


def loud_seconds(signals: reaction.SecondSignals, start_s: float, end_s: float) -> list[float]:
    """Loudest seconds between two stream times, as seconds from start_s."""
    loudness = signals.arrays.get("loudness", np.zeros(0))
    origin = signals.origin_s
    return [
        second + origin - start_s
        for second in captions.select_zoom_seconds(loudness, start_s - origin, end_s - origin)
    ]


def credit_handle(stream: Stream, session: Session) -> str | None:
    streamer = session.get(Streamer, stream.streamer_id) if stream.streamer_id else None
    if streamer is not None:
        return streamer.handle
    try:
        uploader_id = downloader.fetch_video_info(downloader.video_url(stream.video_id)).get("uploader_id")
    except (DownloadError, OSError) as error:
        logger.warning("Could not look up the streamer's handle: %s", error)
        return None
    return uploader_id.removeprefix("@") if uploader_id else None


def build_final_filter(
    ranges: Sequence[tuple[float, float]], zoom_starts: Sequence[float], subtitle_path: Path,
    flash_times: Sequence[float] = (),
) -> str:
    parts = []
    labels = []
    for index, (start, end) in enumerate(ranges):
        parts.append(f"[0:v]trim={start:.3f}:{end:.3f},setpts=PTS-STARTPTS[v{index}]")
        parts.append(f"[0:a]atrim={start:.3f}:{end:.3f},asetpts=PTS-STARTPTS[a{index}]")
        labels.append(f"[v{index}][a{index}]")
    parts.append(f"{''.join(labels)}concat=n={len(ranges)}:v=1:a=1[joined_video][joined_audio]")
    zoom = captions.zoom_expression(zoom_starts)
    width, height = layout.OUTPUT_WIDTH, layout.OUTPUT_HEIGHT
    escaped_subtitles = captions.subtitle_path_for_filter(str(subtitle_path))
    # A short white flash marks the payoff, as on the measured viral clips.
    flashes = "".join(
        f"drawbox=x=0:y=0:w=iw:h=ih:color=white@{FLASH_OPACITY}:t=fill:"
        f"enable='between(t,{time:.3f},{time + FLASH_DURATION_S:.3f})',"
        for time in flash_times
    )
    parts.append(
        f"[joined_video]scale=w='2*trunc({width}*({zoom})/2)':h='2*trunc({height}*({zoom})/2)':eval=frame,"
        f"crop={width}:{height},{flashes}subtitles=filename='{escaped_subtitles}',format=yuv420p[video]"
    )
    parts.append(f"[joined_audio]loudnorm=I={TARGET_LUFS}:TP=-1:LRA=9,aresample=48000[audio]")
    return ";".join(parts)


def render_final(candidate: Candidate, stream: Stream, session: Session) -> Path:
    timing = render_timing(candidate, stream, session)
    base_path = render_base(candidate, stream, session, timing)
    judgement = load_judgement(candidate)
    duration_s = timing.duration_s
    end_s = candidate.start_s + duration_s
    judged_keep = [(float(start), float(end)) for start, end in judgement.get("keep_ranges", [])]
    ranges = captions.keep_ranges_or_all(
        reaction.fit_keep_ranges(judged_keep, candidate.end_s - candidate.start_s, duration_s), duration_s
    )
    if not judged_keep and stream.wav_path and Path(stream.wav_path).is_file():
        ranges = deadair.automatic_keep_ranges(Path(stream.wav_path), candidate.start_s, end_s)
    edited_duration = captions.output_duration(ranges)
    clip_offset_s = candidate.start_s - candidate.clip_start_s
    saved_segments = json.loads(_segment_plan_path(candidate).read_text(encoding="utf-8"))
    words = captions.timed_caption_words(
        _load_words(candidate), judgement.get("caption_words", []), clip_offset_s, ranges,
        lambda time_s: caption_height_at(saved_segments, time_s),
    )
    action_captions = [
        captions.TimedLine(line["text"], mapped, caption_height_at(saved_segments, float(line["at_s"])))
        for line in judgement.get("action_captions", [])
        if (mapped := captions.map_time(float(line["at_s"]), ranges)) is not None
    ]
    payoff = judgement.get("payoff_s")
    payoff_time = captions.map_time(float(payoff), ranges) if payoff is not None else None
    reaction_starts = [start for start, _end in timing.reaction_ranges]
    zoom_starts = [
        mapped
        for time in [
            *reaction_starts, *([payoff] if payoff is not None else []),
            *loud_seconds(timing.signals, candidate.start_s, end_s),
        ]
        if (mapped := captions.map_time(float(time), ranges)) is not None
    ]
    flash_times = [payoff_time] if payoff_time is not None else []

    # Open mid-reaction: show the payoff first, then play the clip from its setup.
    teaser = captions.teaser_range(float(payoff) if payoff is not None else None, duration_s)
    segments = ranges
    if teaser is not None:
        teaser_length = teaser[1] - teaser[0]
        segments = [teaser, *ranges]
        words = captions.shift_words(words, teaser_length)
        action_captions = captions.shift_lines(action_captions, teaser_length)
        zoom_starts = [0.0, *(time + teaser_length for time in zoom_starts)]
        flash_times = [float(payoff) - teaser[0], *(time + teaser_length for time in flash_times)]
        edited_duration += teaser_length
    subtitle_path = RENDERS_DIR / f"{candidate.id}.ass"
    subtitle_path.write_text(
        captions.build_ass(
            words, candidate.hook or "", credit_handle(stream, session), action_captions, edited_duration
        ),
        encoding="utf-8",
    )
    output = RENDERS_DIR / f"{candidate.id}.mp4"
    temporary = RENDERS_DIR / f"{candidate.id}.tmp.mp4"
    _run_ffmpeg(
        [
            "-i", str(base_path),
            "-filter_complex", build_final_filter(
                segments, captions.merge_zoom_starts(zoom_starts), subtitle_path, flash_times
            ),
            "-map", "[video]", "-map", "[audio]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(OUTPUT_FPS),
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(temporary),
        ]
    )
    os.replace(temporary, output)
    edited_duration = trim_black_tail(output, edited_duration)
    _save_previews(output, candidate.id, edited_duration)
    candidate.render_path = str(output)
    if candidate.status is CandidateStatus.ai_passed:
        candidate.status = CandidateStatus.rendered
    session.add(candidate)
    session.commit()
    return output


def render_stream(stream: Stream, session: Session) -> tuple[list[Path], int]:
    rendered: list[Path] = []
    failures = 0
    for candidate in detector.stream_candidates(stream, session):
        if candidate.status not in RENDERABLE_STATUSES:
            continue
        try:
            rendered.append(render_final(candidate, stream, session))
        except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
            logger.warning("Could not render clip %s: %s", candidate.id, error)
            failures += 1
    return rendered, failures
