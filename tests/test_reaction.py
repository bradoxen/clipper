import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipper.db import Candidate, Stream
from clipper.editor import layout, reaction
from clipper.signals import visual

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def signal(values: dict[int, float], length: int = 30) -> np.ndarray:
    array = np.zeros(length, dtype=np.float32)
    for second, value in values.items():
        array[second] = value
    return array


def test_reaction_is_followed_while_the_face_keeps_reacting() -> None:
    face = signal({5: 0.6, 6: 1.0, 7: 0.8, 8: 0.5, 9: 0.4, 10: 0.36, 11: 0.2})

    assert reaction.extend_reaction_end(5.0, 8.0, [face], limit_s=30.0) == 11.0


def test_loudness_alone_keeps_the_reaction_going() -> None:
    face = signal({5: 1.0, 6: 1.0})
    loudness = signal({5: 0.5, 6: 0.9, 7: 0.8, 8: 0.6})

    assert reaction.extend_reaction_end(5.0, 7.0, [face, loudness], limit_s=30.0) == 9.0


def test_reaction_that_has_ended_is_not_extended() -> None:
    face = signal({5: 1.0, 6: 1.0, 7: 0.1})

    assert reaction.extend_reaction_end(5.0, 7.0, [face], limit_s=30.0) == 7.0
    assert reaction.extend_reaction_end(5.0, 7.0, [np.zeros(30)], limit_s=30.0) == 7.0
    assert reaction.extend_reaction_end(5.0, 7.0, [], limit_s=30.0) == 7.0


def test_a_signal_that_stays_quiet_in_the_reaction_cannot_extend_it() -> None:
    face = signal({5: 1.0, 6: 1.0, 7: 0.75, 8: 0.41})
    # Background game noise is louder after the reaction than the streamer was during it.
    loudness = signal({5: 0.05, 6: 0.08, **{second: 0.2 for second in range(7, 20)}})

    assert reaction.extend_reaction_end(5.0, 7.0, [face, loudness], limit_s=30.0) == 9.0


def test_extension_stops_at_six_seconds_and_at_the_limit() -> None:
    face = np.ones(40, dtype=np.float32)

    assert reaction.extend_reaction_end(5.0, 7.5, [face], limit_s=40.0) == 13.5
    assert reaction.extend_reaction_end(5.0, 7.5, [face], limit_s=9.2) == 9.2


def test_clip_signals_are_shifted_to_the_candidate_start() -> None:
    # Measured from a clip file that starts at 100 s; the Short starts at 104 s.
    face = signal({5: 1.0, 6: 1.0, 7: 0.9, 8: 0.5, 9: 0.1})
    signals = reaction.SecondSignals(100.0, {"facecam_reaction": face})

    ranges = reaction.follow_reactions([(1.0, 3.0), (3.5, 4.0)], signals, clip_start_s=104.0, limit_s=20.0)

    assert ranges == [(1.0, 5.0)]


def test_clip_ends_just_after_the_extended_reaction() -> None:
    longer = reaction.clip_end_after_reactions([(10.0, 22.0)], duration_s=20.0, limit_s=25.0)
    trimmed = reaction.clip_end_after_reactions([(5.0, 14.0)], duration_s=20.0, limit_s=25.0)

    assert longer == pytest.approx(22.7)
    assert trimmed == pytest.approx(14.7)


def test_clip_end_stays_in_the_file_and_keeps_payoff_and_length() -> None:
    assert reaction.clip_end_after_reactions([(10.0, 22.0)], 20.0, limit_s=22.3) == pytest.approx(22.3)
    assert reaction.clip_end_after_reactions([(2.0, 4.0)], 20.0, 25.0) == reaction.MIN_CLIP_LENGTH_S
    assert reaction.clip_end_after_reactions([(2.0, 4.0)], 20.0, 25.0, payoff_s=15.0) == pytest.approx(15.7)
    assert reaction.clip_end_after_reactions([(2.0, 4.0)], 6.0, 25.0) == pytest.approx(6.0)
    assert reaction.clip_end_after_reactions([], 20.0, 25.0) == 20.0


def test_cut_inside_a_word_waits_for_the_word_to_end() -> None:
    words = [(13.9, 14.4), (15.0, 15.3)]

    assert reaction.finish_word(14.1, words, limit_s=20.0) == pytest.approx(14.4)
    assert reaction.finish_word(14.7, words, limit_s=20.0) == 14.7
    assert reaction.finish_word(14.1, words, limit_s=14.2) == pytest.approx(14.2)


def test_keep_ranges_follow_the_new_length() -> None:
    judged = [(0.0, 5.0), (6.0, 12.0), (14.0, 20.0)]

    assert reaction.fit_keep_ranges(judged, 20.0, 23.0) == [(0.0, 5.0), (6.0, 12.0), (14.0, 23.0)]
    assert reaction.fit_keep_ranges(judged, 20.0, 13.0) == [(0.0, 5.0), (6.0, 12.0)]
    assert reaction.fit_keep_ranges([(0.0, 5.0), (6.0, 15.0)], 20.0, 20.0) == [(0.0, 5.0), (6.0, 15.0)]


def test_stream_signals_are_used_when_saved(tmp_path: Path) -> None:
    signals_path = tmp_path / "signals.npz"
    np.savez(signals_path, facecam_reaction=np.ones(5), loudness=np.zeros(5), laughter=np.ones(5))
    stream = Stream(video_id="abc12345678", title="t", signals_path=str(signals_path))
    candidate = Candidate(stream_id=1, peak_t=2, start_s=1, end_s=3, total_score=1)

    signals = reaction.load_reaction_signals(candidate, stream, session=None)

    assert signals.origin_s == 0.0
    assert set(signals.arrays) == {"facecam_reaction", "loudness"}


@needs_ffmpeg
def test_clip_signals_are_measured_from_the_clip_when_the_stream_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "100_108.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=10:d=8",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=8", "-af", "volume='if(between(t,4,6),1,0.05)':eval=frame",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )
    crops: list[dict[str, int]] = []

    def fake_visual(path: Path, length: int, crop: dict[str, int]) -> dict[str, np.ndarray]:
        crops.append(crop)
        return {"facecam_reaction": np.full(length, 0.5, dtype=np.float32), "gameplay_action": np.zeros(length)}

    monkeypatch.setattr(layout, "stream_facecam", lambda *_args: visual.Box(10, 20, 30, 40))
    monkeypatch.setattr(visual, "visual_signals", fake_visual)
    stream = Stream(video_id="abc12345678", title="t")
    candidate = Candidate(
        stream_id=1, peak_t=105, start_s=101, end_s=107, clip_start_s=100, clip_end_s=108,
        total_score=1, raw_clip_path=str(clip),
    )

    signals = reaction.load_reaction_signals(candidate, stream, session=None)
    again = reaction.load_reaction_signals(candidate, stream, session=None)

    assert signals.origin_s == 100.0
    assert crops == [{"x": 30, "y": 60, "w": 90, "h": 120}]
    assert len(signals.arrays["loudness"]) in (8, 9)
    assert int(np.argmax(signals.arrays["loudness"])) in (4, 5)
    assert np.array_equal(again.arrays["loudness"], signals.arrays["loudness"])
    assert clip.with_suffix(".signals.npz").is_file()
