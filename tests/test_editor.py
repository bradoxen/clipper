import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session

from clipper import downloader
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, get_engine, init_db
from clipper.editor import layout, render
from clipper.editor.layout import LayoutPlan, Rect, SegmentPlan
from clipper.signals import common, visual

SOURCES = [(1920, 1080), (1280, 720)]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def inside(rect: Rect, width: int, height: int) -> bool:
    return (
        rect.x >= 0 and rect.y >= 0 and rect.w > 0 and rect.h > 0
        and rect.x + rect.w <= width and rect.y + rect.h <= height
    )


def is_even(rect: Rect) -> bool:
    return rect.w % 2 == 0 and rect.h % 2 == 0


@pytest.mark.parametrize(("width", "height"), SOURCES)
@pytest.mark.parametrize(
    "camera_share",
    [(0.0, 0.46, 0.31, 0.54), (0.75, 0.0, 0.25, 0.3), (0.35, 0.3, 0.3, 0.4), (0.9, 0.8, 0.2, 0.3)],
)
def test_facecam_layout_stays_inside_the_frame(
    width: int, height: int, camera_share: tuple[float, float, float, float]
) -> None:
    x, y, w, h = camera_share
    camera = Rect(int(width * x), int(height * y), int(width * w), int(height * h))

    plan = layout.facecam_layout(width, height, camera)

    assert inside(plan.gameplay, width, height) and is_even(plan.gameplay)
    assert inside(plan.facecam, width, height) and is_even(plan.facecam)
    assert plan.facecam.w / plan.facecam.h == pytest.approx(1080 / 640, abs=0.02)
    assert plan.gameplay.w / plan.gameplay.h == pytest.approx(1080 / 1280, abs=0.01)


def test_gameplay_crop_avoids_a_left_side_camera() -> None:
    plan = layout.facecam_layout(1920, 1080, Rect(0, 498, 591, 582))

    assert plan.gameplay.x >= 591


def test_gameplay_crop_avoids_a_right_side_camera() -> None:
    plan = layout.facecam_layout(1920, 1080, Rect(1500, 0, 420, 300))

    assert plan.gameplay.x + plan.gameplay.w <= 1500


@pytest.mark.parametrize(("width", "height"), SOURCES)
def test_plain_layout_is_a_centered_crop(width: int, height: int) -> None:
    plan = layout.plain_layout(width, height)

    assert plan.facecam is None
    assert inside(plan.gameplay, width, height) and is_even(plan.gameplay)
    assert abs((plan.gameplay.x * 2 + plan.gameplay.w) - width) <= 2


def test_facecam_box_scales_to_source_size() -> None:
    assert layout.scale_facecam(visual.Box(0, 166, 197, 194), 1920) == Rect(0, 498, 591, 582)


FACECAM_PLAN = LayoutPlan(gameplay=Rect(600, 0, 910, 1080), facecam=Rect(0, 500, 590, 350))
PLAIN_PLAN = LayoutPlan(gameplay=Rect(528, 0, 864, 1080))


def test_filters_describe_each_layout() -> None:
    camera_plan = layout.camera_layout(1920, 1080, 960)

    facecam_filter = render.build_filter([SegmentPlan(0, 5, FACECAM_PLAN)])
    assert "vstack=inputs=2" in facecam_filter and "crop=590:350:0:500" in facecam_filter
    assert "boxblur" in render.build_filter([SegmentPlan(0, 5, PLAIN_PLAN)])
    assert "scale=1080:1920" in render.build_filter([SegmentPlan(0, 5, camera_plan)])


def test_scenes_with_different_layouts_are_joined() -> None:
    camera_plan = layout.camera_layout(1920, 1080, 960)
    segments = [SegmentPlan(0, 4, FACECAM_PLAN), SegmentPlan(4, 9, camera_plan)]

    graph = render.build_filter(segments)

    assert "split=2[in0][in1]" in graph
    assert "trim=4.000:9.000" in graph
    assert "concat=n=2:v=1:a=0[video]" in graph


@pytest.mark.parametrize(("width", "height"), SOURCES)
@pytest.mark.parametrize("face_x", [0, 400, 1900])
def test_camera_layout_is_full_height_9_16_inside_the_frame(width: int, height: int, face_x: int) -> None:
    plan = layout.camera_layout(width, height, face_x * width / 1920)

    assert plan.fill_screen
    assert inside(plan.gameplay, width, height) and is_even(plan.gameplay)
    assert plan.gameplay.w / plan.gameplay.h == pytest.approx(9 / 16, abs=0.01)


def test_short_scenes_are_merged_into_their_neighbours() -> None:
    assert layout.merge_short_segments([0.5, 6.0, 6.8, 19.5], 20.0, 1.5) == [(0.0, 6.0), (6.0, 20.0)]
    assert layout.merge_short_segments([], 20.0, 1.5) == [(0.0, 20.0)]


FACECAM_BOX = visual.Box(0, 166, 197, 194)


def test_steady_large_face_with_empty_facecam_switches_to_camera_layout() -> None:
    frames = [[visual.Box(250, 60, 160, 160)], [visual.Box(260, 62, 158, 158)], [visual.Box(255, 58, 162, 162)]]

    plan = layout.choose_segment_layout(frames, FACECAM_BOX, 1920, 1080, FACECAM_PLAN)

    assert plan.fill_screen
    assert plan.gameplay.x < 3 * 335 < plan.gameplay.x + plan.gameplay.w


def test_normal_facecam_face_keeps_the_split_layout() -> None:
    frames = [[visual.Box(40, 240, 84, 84), visual.Box(300, 50, 200, 200)]] * 3

    assert layout.choose_segment_layout(frames, FACECAM_BOX, 1920, 1080, FACECAM_PLAN) == FACECAM_PLAN


def test_moving_game_character_faces_do_not_trigger_camera_layout() -> None:
    frames = [[visual.Box(50, 60, 150, 150)], [visual.Box(400, 80, 140, 140)], [visual.Box(220, 40, 170, 170)]]

    assert layout.choose_segment_layout(frames, None, 1920, 1080, PLAIN_PLAN) == PLAIN_PLAN


def test_one_large_face_in_one_sample_is_not_enough() -> None:
    frames = [[visual.Box(250, 60, 160, 160)], [], []]

    assert layout.choose_segment_layout(frames, None, 1920, 1080, PLAIN_PLAN) == PLAIN_PLAN


def test_captions_follow_each_scene_layout() -> None:
    saved = [
        {"start_s": 0.0, "end_s": 4.0, "kind": "facecam"},
        {"start_s": 4.0, "end_s": 9.0, "kind": "camera"},
    ]

    assert render.caption_height_at(saved, 1.0) == layout.FACECAM_HEIGHT
    assert render.caption_height_at(saved, 5.0) == render.captions.LOWER_THIRD_Y


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


def make_video(path: Path, color_source: str = "testsrc=s=1280x720:r=30:d=6") -> Path:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", color_source, "-f", "lavfi",
         "-i", "sine=frequency=440:duration=6", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


@needs_ffmpeg
@pytest.mark.skipif(
    not (common.MODELS_DIR / "blaze_face_short_range.tflite").is_file(),
    reason="face model is not downloaded",
)
def test_black_video_has_no_facecam(tmp_path: Path) -> None:
    clip = make_video(tmp_path / "black.mp4", "color=c=black:s=1280x720:r=30:d=6")

    assert layout.detect_facecam(clip) is None


@pytest.fixture
def rendering(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Session, Stream, Candidate]]:
    monkeypatch.setattr(render, "RENDERS_DIR", tmp_path / "folder with spaces" / "renders")
    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    clip = make_video(tmp_path / "clip.mp4")
    monkeypatch.setattr(layout, "detect_facecam", lambda _path: None)
    with Session(engine) as session:
        stream = Stream(video_id="abc12345678", title="t", duration_s=100.0)
        session.add(stream)
        session.commit()
        candidate = Candidate(
            stream_id=stream.id, peak_t=12, start_s=11, end_s=14, clip_start_s=10, clip_end_s=16,
            total_score=1, raw_clip_path=str(clip), status=CandidateStatus.ai_passed,
        )
        session.add(candidate)
        session.commit()
        session.refresh(candidate)
        yield session, stream, candidate


@needs_ffmpeg
def test_render_makes_a_vertical_video_with_sound_and_previews(rendering: tuple) -> None:
    session, stream, candidate = rendering

    output = render.render_base(candidate, stream, session)

    width, height, duration = layout.video_size_and_duration(output)
    assert (width, height) == (1080, 1920)
    assert duration == pytest.approx(3.0, abs=0.15)
    assert candidate.base_render_path == str(output)
    audio = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name",
         "-of", "csv=p=0", str(output)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert audio.strip() == "aac"
    previews = sorted((render.RENDERS_DIR / "previews").glob(f"{candidate.id}_*.jpg"))
    assert len(previews) == 3


@needs_ffmpeg
def test_render_follows_the_reaction_past_the_judged_end(rendering: tuple, tmp_path: Path) -> None:
    session, stream, candidate = rendering
    # Stream seconds 11-14 react; the judge marked only 11.5-13 and ended the clip at 14.
    signals_path = tmp_path / "signals.npz"
    np.savez(
        signals_path,
        facecam_reaction=np.array([0] * 11 + [0.8, 1.0, 0.6, 0.5] + [0] * 5, dtype=np.float32),
        loudness=np.zeros(20, dtype=np.float32),
    )
    stream.signals_path = str(signals_path)
    (tmp_path / "clip.judgement.json").write_text(
        json.dumps({"reaction_ranges": [[0.5, 2.0]], "payoff_s": 1.0}), encoding="utf-8"
    )

    timing = render.render_timing(candidate, stream, session)
    output = render.render_base(candidate, stream, session, timing)

    assert timing.reaction_ranges == [(0.5, 4.0)]
    assert timing.duration_s == pytest.approx(4.7)
    assert layout.video_size_and_duration(output)[2] == pytest.approx(4.7, abs=0.15)
    saved = json.loads((render.RENDERS_DIR / f"{candidate.id}_layout.json").read_text(encoding="utf-8"))
    assert saved[-1]["end_s"] == pytest.approx(4.7)


def test_unapproved_clip_is_refused(rendering: tuple) -> None:
    session, stream, candidate = rendering
    candidate.status = CandidateStatus.ai_rejected

    with pytest.raises(ValueError, match="AI judge"):
        render.render_base(candidate, stream, session)


def test_render_all_skips_rejected_and_continues_after_failure(
    rendering: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, stream, candidate = rendering
    session.add(
        Candidate(
            stream_id=stream.id, peak_t=30, start_s=0, end_s=9, total_score=2,
            status=CandidateStatus.ai_rejected,
        )
    )
    session.commit()

    def broken(*_args: object) -> Path:
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(render, "render_final", broken)

    assert render.render_stream(stream, session) == ([], 1)


@needs_ffmpeg
def test_final_render_applies_cuts_captions_and_status(
    rendering: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, stream, candidate = rendering
    monkeypatch.setattr(render, "credit_handle", lambda *_args: "someone")
    words_path = tmp_path / "clip.words.json"
    words_path.write_text(
        json.dumps({"language": "hi", "words": [{"word": "भाई", "start": 1.2, "end": 1.6}]}),
        encoding="utf-8",
    )
    candidate.words_path = str(words_path)
    candidate.hook = "Big moment"
    (tmp_path / "clip.judgement.json").write_text(
        json.dumps(
            {
                "keep_ranges": [[0.0, 1.0], [2.0, 3.0]],
                "caption_words": [{"index": 0, "text": "bhai"}],
                "action_captions": [{"at_s": 0.2, "text": "*screams*"}],
                "payoff_s": 2.5,
            }
        ),
        encoding="utf-8",
    )

    output = render.render_final(candidate, stream, session)

    width, height, duration = layout.video_size_and_duration(output)
    assert (width, height) == (1080, 1920)
    assert duration == pytest.approx(2.0, abs=0.2)
    assert candidate.status is CandidateStatus.rendered
    assert candidate.render_path == str(output)
    subtitles = (render.RENDERS_DIR / f"{candidate.id}.ass").read_text(encoding="utf-8")
    assert "BHAI" in subtitles and "BIG MOMENT" in subtitles and "@someone" in subtitles
    assert "*SCREAMS*" in subtitles


def test_final_filter_adds_flash_and_louder_sound() -> None:
    graph = render.build_final_filter([(0.0, 5.0)], [1.0], Path("C:/x/sub.ass"), [2.0])

    assert "drawbox" in graph and "between(t,2.000,2.120)" in graph
    assert f"loudnorm=I={render.TARGET_LUFS}" in graph


def test_reaction_view_gives_a_large_camera_most_of_the_screen() -> None:
    plan = layout.reaction_layout(2560, 1440, Rect(0, 600, 1000, 800))

    assert plan.facecam_height == layout.REACTION_FACECAM_HEIGHT
    assert inside(plan.facecam, 2560, 1440) and inside(plan.gameplay, 2560, 1440)
    assert plan.facecam.w / plan.facecam.h == pytest.approx(1080 / 1250, abs=0.02)
    assert render.layout_kind(plan) == "reaction"
    assert f"scale=1080:{layout.REACTION_FACECAM_HEIGHT}" in render.build_filter([SegmentPlan(0, 3, plan)])


def upscale(plan: LayoutPlan) -> float:
    return max(layout.OUTPUT_WIDTH / plan.facecam.w, plan.facecam_height / plan.facecam.h)


def test_reaction_view_caps_how_much_a_small_camera_is_enlarged() -> None:
    # IShowSpeed's facecam at 1440p: 517x333 px.
    plan = layout.reaction_layout(2560, 1440, Rect(0, 613, 517, 333))

    assert upscale(plan) <= layout.MAX_CAMERA_UPSCALE + 0.01
    assert plan.facecam_height < layout.REACTION_FACECAM_HEIGHT
    assert plan.facecam.w / plan.facecam.h == pytest.approx(1080 / plan.facecam_height, abs=0.02)
    assert inside(plan.facecam, 2560, 1440) and is_even(plan.facecam) and is_even(plan.gameplay)
    assert plan.gameplay.w / plan.gameplay.h == pytest.approx(1080 / (1920 - plan.facecam_height), abs=0.01)
    assert render.layout_kind(plan) == "reaction"


def test_too_narrow_a_camera_is_shown_whole_at_the_least_enlargement() -> None:
    # The same facecam at 1080p is only 388 px wide, so full width needs 2.8x whatever the height.
    plan = layout.reaction_layout(1920, 1080, Rect(0, 460, 388, 250))

    assert (plan.facecam.w, plan.facecam.h) == (388, 250)
    assert plan.facecam_height == 694
    assert upscale(plan) == pytest.approx(1080 / 388, abs=0.01)
    assert inside(plan.gameplay, 1920, 1080) and is_even(plan.gameplay)


def test_facecam_panel_is_capped_too() -> None:
    plan = layout.facecam_layout(1920, 1080, Rect(1400, 0, 520, 200))

    assert plan.facecam_height == 440
    assert upscale(plan) <= layout.MAX_CAMERA_UPSCALE + 0.01
    assert inside(plan.facecam, 1920, 1080) and is_even(plan.facecam)
    assert render.layout_kind(plan) == "facecam"


def test_captions_sit_on_the_saved_seam() -> None:
    saved = [{"start_s": 0.0, "end_s": 4.0, "kind": "reaction", "seam_y": 730}]

    assert render.caption_height_at(saved, 1.0) == 730


def test_reaction_ranges_split_scenes_and_switch_layout() -> None:
    reaction = layout.reaction_layout(1920, 1080, Rect(0, 460, 388, 250))
    camera_plan = layout.camera_layout(1920, 1080, 960)
    segments = [SegmentPlan(0.0, 10.0, FACECAM_PLAN), SegmentPlan(10.0, 20.0, camera_plan)]

    result = layout.with_reactions(segments, [(4.0, 7.0), (12.0, 15.0)], reaction)

    assert [(s.start_s, s.end_s) for s in result] == [
        (0.0, 4.0), (4.0, 7.0), (7.0, 10.0), (10.0, 12.0), (12.0, 15.0), (15.0, 20.0),
    ]
    assert [render.layout_kind(s.plan) for s in result] == [
        "facecam", "reaction", "facecam", "camera", "camera", "camera",
    ]


def test_without_a_facecam_reactions_change_nothing() -> None:
    segments = [SegmentPlan(0.0, 10.0, PLAIN_PLAN)]

    assert layout.with_reactions(segments, [(2.0, 5.0)], None) == segments


def test_detected_facecam_is_remembered_for_the_streamer(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def fake_detect(path: Path) -> visual.Box:
        calls.append(path)
        return visual.Box(1, 2, 30, 40)

    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    monkeypatch.setattr(layout, "detect_facecam", fake_detect)
    with Session(engine) as session:
        streamer = Streamer(name="S", channel_id="UCPLACEHOLDER00000000001", handle="s")
        session.add(streamer)
        session.commit()
        stream = Stream(video_id="abc12345678", title="t", duration_s=10.0, streamer_id=streamer.id)

        first = layout.stream_facecam(stream, session, tmp_path / "clip.mp4")
        second = layout.stream_facecam(stream, session, tmp_path / "clip.mp4")

    assert first == second == visual.Box(1, 2, 30, 40)
    assert len(calls) == 1
