import json
from pathlib import Path

from clipper.db import Candidate
from clipper.editor import render

JUDGEMENT = {
    "payoff_s": 11.0,
    "reaction_ranges": [[1.0, 3.0], [10.5, 16.5]],
    "keep_ranges": [],
    "action_captions": [{"at_s": 1.5, "text": "*a*"}, {"at_s": 12.0, "text": "*b*"}],
    "story_cards": [],
    "narration": [{"at_s": 0.5, "text": "hi"}],
    "title": "unchanged",
}


def test_later_start_moves_every_time_earlier_and_drops_passed_ones() -> None:
    shifted = render.shift_judgement_times(JUDGEMENT, 2.0)

    assert shifted["payoff_s"] == 9.0
    assert shifted["reaction_ranges"] == [[0.0, 1.0], [8.5, 14.5]]
    assert shifted["action_captions"] == [{"at_s": 10.0, "text": "*b*"}]
    assert shifted["narration"] == []
    assert shifted["title"] == "unchanged"


def test_earlier_start_moves_every_time_later() -> None:
    shifted = render.shift_judgement_times(JUDGEMENT, -2.0)

    assert shifted["payoff_s"] == 13.0
    assert shifted["reaction_ranges"] == [[3.0, 5.0], [12.5, 18.5]]
    assert [line["at_s"] for line in shifted["action_captions"]] == [3.5, 14.0]


def test_payoff_before_the_new_start_is_removed() -> None:
    assert render.shift_judgement_times({"payoff_s": 1.0}, 2.0)["payoff_s"] is None


def test_saved_judgement_file_is_rewritten(tmp_path: Path) -> None:
    clip = tmp_path / "100_140.mp4"
    (tmp_path / "100_140.judgement.json").write_text(json.dumps(JUDGEMENT), encoding="utf-8")
    candidate = Candidate(stream_id=1, peak_t=0, start_s=0, end_s=1, total_score=0, raw_clip_path=str(clip))

    render.apply_start_shift(candidate, 2.0)

    assert render.load_judgement(candidate)["payoff_s"] == 9.0
