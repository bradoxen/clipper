import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from sqlalchemy.engine import Engine
from sqlmodel import Session

from clipper import ai_judge, downloader
from clipper.ai_judge import ClipFrame, ClipJudgement, ClipVerdict
from clipper.config import load_settings
from clipper.db import Candidate, CandidateStatus, Stream, get_engine, init_db
from clipper.signals.chat import ChatMessage

CONTEXT = {
    "min_length_s": 20.0, "max_length_s": 45.0, "clip_duration_s": 43.0,
    "require_gta_title": True,
}
WORDS = [
    {"word": "one", "start": 2.0, "end": 2.5},
    {"word": "two", "start": 5.0, "end": 5.5},
    {"word": "three", "start": 24.0, "end": 24.8},
    {"word": "four", "start": 30.0, "end": 30.6},
    {"word": "five", "start": 41.0, "end": 41.5},
]


def judgement(**overrides: Any) -> dict[str, Any]:
    values = {
        "virality_score": 8,
        "category": "rage_fail",
        "start_s": 5.1,
        "end_s": 30.5,
        "hook": "Bhai ka gussa dekho",
        "title": "GTA 6 mein bhai ka gussa",
        "description": "Bhai police se bhag raha tha.",
        "reason": "A strong reaction with clear payoff.",
        "storyline": "He plans an escape, crashes, and loses it.",
        "narration": [{"at_s": 1.0, "text": "Plan bilkul perfect tha."}],
        "standalone_cutscene": False,
        "story_spoiler": False,
        "graphic_violence_in_opening": False,
    }
    return {**values, **overrides}


class TestVerdictValidation:
    def test_good_answer_passes(self) -> None:
        verdict = ClipVerdict.model_validate(judgement(), context=CONTEXT)

        assert verdict.virality_score == 8

    @pytest.mark.parametrize(
        "overrides",
        [
            {"virality_score": 0},
            {"virality_score": 11},
            {"category": "dance"},
            {"hook": "one two three four five six seven eight"},
            {"title": "x" * 71},
            {"title": "A title without the game"},
            {"start_s": 5.0, "end_s": 15.0},
            {"start_s": 0.0, "end_s": 42.0, "narration": [{"at_s": 99.0, "text": "late"}]},
            {"start_s": 20.0, "end_s": 50.0},
            {"narration": [{"at_s": 1.0, "text": "x"}] * 5},
        ],
    )
    def test_bad_answers_fail(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            ClipVerdict.model_validate(judgement(**overrides), context=CONTEXT)

    def test_non_gta_test_streams_do_not_need_a_false_gta_title(self) -> None:
        context = {**CONTEXT, "require_gta_title": False}

        verdict = ClipVerdict.model_validate(judgement(title="Chained Together rage"), context=context)

        assert verdict.title == "Chained Together rage"


class TestSnapping:
    def test_cuts_move_to_the_nearest_word_edges(self) -> None:
        assert ai_judge.snap_to_words(5.3, 30.0, WORDS, 20, 45, 43) == (5.0, 30.6)

    def test_length_stays_allowed_when_the_nearest_word_is_too_soon(self) -> None:
        start, end = ai_judge.snap_to_words(5.0, 24.0, WORDS, 20, 45, 43)

        assert start == 5.0
        assert end - start >= 20

    def test_far_away_words_do_not_move_the_cut(self) -> None:
        sparse = [{"word": "Yeah!", "start": 30.0, "end": 30.4}]

        assert ai_judge.snap_to_words(15.5, 43.0, sparse, 20, 45, 43) == (15.5, 43.0)

    def test_no_words_keeps_the_chosen_range(self) -> None:
        assert ai_judge.snap_to_words(3.0, 30.0, [], 20, 45, 43) == (3.0, 30.0)

    def test_too_long_range_is_trimmed(self) -> None:
        assert ai_judge.snap_to_words(0.0, 60.0, [], 20, 45, 60) == (0.0, 45.0)

    def test_range_stays_inside_the_clip(self) -> None:
        start, end = ai_judge.snap_to_words(35.0, 43.0, [], 20, 45, 43)

        assert end == 43
        assert end - start == 20


def test_frames_cover_the_clip_and_crowd_around_the_peak() -> None:
    times = ai_judge.frame_times(43.0, 25.0)

    assert times[0] == 0
    assert times[-1] < 43
    assert sum(22 <= t <= 28 for t in times) >= 6
    assert times == sorted(set(times))


def test_chat_sample_is_limited_and_moved_onto_the_clip_timeline() -> None:
    messages = [ChatMessage(100 + i * 0.1, f"m{i}") for i in range(600)]

    lines = ai_judge.sample_chat(messages, 90.0, 133.0, 19)

    assert len(lines) == ai_judge.CHAT_SAMPLE_SIZE
    assert lines[0][1] == "m90"
    assert lines[0][0] == pytest.approx(0.0)
    assert ai_judge.sample_chat(messages[:2], 90.0, 133.0, 0)[0][0] == pytest.approx(10.0)


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def parse(self, **request: Any) -> Any:
        self.calls.append(request)
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def fake_client(*responses: Any) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(list(responses))))


def response(output: dict[str, Any] | None = None, stop_reason: str = "end_turn") -> Any:
    parsed = ClipJudgement.model_validate(output) if output is not None else None
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
    )


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


@pytest.fixture
def setup(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Session, Stream, Candidate]]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    monkeypatch.setattr(
        ai_judge, "extract_clip_frames", lambda *_args: [ClipFrame("Frame at 1.0 s", b"jpeg")]
    )
    chat_path = tmp_path / "chat.json"
    chat_path.write_text("", encoding="utf-8")
    clip_path = tmp_path / "95_138.mp4"
    clip_path.write_bytes(b"clip")
    words_path = tmp_path / "95_138.words.json"
    words_path.write_text(json.dumps({"language": "hi", "words": WORDS}), encoding="utf-8")
    with Session(engine) as session:
        stream = Stream(
            video_id="abc12345678", title="GTA 6 first stream", duration_s=500.0,
            chat_path=str(chat_path),
        )
        session.add(stream)
        session.commit()
        candidate = Candidate(
            stream_id=stream.id, peak_t=120, start_s=100, end_s=133, clip_start_s=95, clip_end_s=138,
            total_score=0.7, signal_scores={"laughter": 0.8}, transcript="one two",
            raw_clip_path=str(clip_path), words_path=str(words_path),
        )
        session.add(candidate)
        session.commit()
        session.refresh(candidate)
        yield session, stream, candidate


def run_judge(setup: tuple, client: Any) -> ai_judge.JudgeReport:
    session, stream, _ = setup
    signals = {"laughter": np.zeros(500), "chat_keywords": np.zeros(500)}
    return ai_judge.judge_candidates(stream, session, load_settings(), signals, client=client)


def test_high_score_passes_and_saves_every_field(setup: tuple, tmp_path: Path) -> None:
    _, stream, candidate = setup
    client = fake_client(response(judgement()))

    report = run_judge(setup, client)

    assert candidate.status is CandidateStatus.ai_passed
    assert candidate.ai_score == 8
    assert candidate.category == "rage_fail"
    assert candidate.hook == "Bhai ka gussa dekho"
    assert (candidate.start_s, candidate.end_s) == (100.0, 125.6)
    assert candidate.ai_reason.startswith("A strong")
    assert stream.status == "judged"
    saved = json.loads((tmp_path / "95_138.judgement.json").read_text(encoding="utf-8"))
    assert saved["storyline"].startswith("He plans")
    assert report.input_tokens == 1000
    assert report.cost_usd == pytest.approx(0.003)


def test_request_uses_settings_images_and_no_forced_tool(setup: tuple) -> None:
    client = fake_client(response(judgement()))

    run_judge(setup, client)

    request = client.beta.messages.calls[0]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["output_format"] is ClipJudgement
    assert request["fallbacks"] == "default"
    assert "tool_choice" not in request
    kinds = [block["type"] for block in request["messages"][0]["content"]]
    assert "image" in kinds
    assert "[5.0]two" in request["messages"][0]["content"][0]["text"]


def test_low_score_is_rejected(setup: tuple) -> None:
    run_judge(setup, fake_client(response(judgement(virality_score=4))))

    assert setup[2].status is CandidateStatus.ai_rejected


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ("standalone_cutscene", "cutscene"),
        ("story_spoiler", "spoiler"),
        ("graphic_violence_in_opening", "violence"),
    ],
)
def test_policy_problems_reject_even_a_high_score(setup: tuple, flag: str, reason: str) -> None:
    run_judge(setup, fake_client(response(judgement(virality_score=10, **{flag: True}))))

    assert setup[2].status is CandidateStatus.ai_rejected
    assert reason in setup[2].rejection_reason


def test_invalid_answer_is_sent_back_for_correction(setup: tuple) -> None:
    client = fake_client(response(judgement(hook="far too many words in this particular hook")), response(judgement()))

    run_judge(setup, client)

    assert setup[2].status is CandidateStatus.ai_passed
    assert "previous answer was invalid" in client.beta.messages.calls[1]["messages"][0]["content"][-1]["text"]


def test_clip_stays_unjudged_after_repeated_bad_answers(setup: tuple) -> None:
    bad = judgement(title="No game name")
    report = run_judge(setup, fake_client(response(bad), response(bad), response(bad)))

    assert report.failed == 1
    assert setup[2].status is CandidateStatus.candidate


def test_refusal_is_recorded_as_rejected(setup: tuple) -> None:
    run_judge(setup, fake_client(response(None, stop_reason="refusal")))

    assert setup[2].status is CandidateStatus.ai_rejected
    assert "declined" in setup[2].rejection_reason


def test_already_judged_clips_are_not_paid_for_twice(setup: tuple) -> None:
    run_judge(setup, fake_client(response(judgement())))
    client = fake_client()

    report = run_judge(setup, client)

    assert report.judged == []
    assert client.beta.messages.calls == []


def test_missing_api_key_stops_before_any_work(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    with pytest.raises(ai_judge.JudgeError, match="ANTHROPIC_API_KEY"):
        run_judge(setup, fake_client())


@pytest.fixture
def chat_queue(setup: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    queue = tmp_path / "queue"
    monkeypatch.setattr(ai_judge, "JUDGE_QUEUE_DIR", queue)
    monkeypatch.setattr(ai_judge, "build_contact_sheet", lambda *_args: b"sheet")
    return queue


def export_clip(setup: tuple) -> Path:
    session, stream, _ = setup
    signals = {"laughter": np.zeros(500), "chat_keywords": np.zeros(500)}
    return ai_judge.export_for_chat_judging(stream, session, load_settings(), signals)[0]


def test_chat_judging_export_writes_everything_needed(setup: tuple, chat_queue: Path) -> None:
    folder = export_clip(setup)

    assert (folder / "frames.jpg").read_bytes() == b"sheet"
    assert "[5.0]two" in (folder / "packet.md").read_text(encoding="utf-8")
    instructions = (chat_queue / "abc12345678" / "INSTRUCTIONS.md").read_text(encoding="utf-8")
    assert "virality_score" in instructions
    assert "short-form editor" in instructions


def test_chat_verdict_is_applied_like_an_api_answer(setup: tuple, chat_queue: Path, tmp_path: Path) -> None:
    session, stream, candidate = setup
    folder = export_clip(setup)
    (folder / "verdict.json").write_text(json.dumps(judgement()), encoding="utf-8")

    report, problems = ai_judge.import_chat_verdicts(stream, session, load_settings())

    assert problems == []
    assert report.judged == [candidate]
    assert candidate.status is CandidateStatus.ai_passed
    assert (candidate.start_s, candidate.end_s) == (100.0, 125.6)
    assert (tmp_path / "95_138.judgement.json").is_file()


def test_invalid_chat_verdict_is_reported_and_left_unjudged(setup: tuple, chat_queue: Path) -> None:
    session, stream, candidate = setup
    folder = export_clip(setup)
    (folder / "verdict.json").write_text(json.dumps(judgement(title="No game")), encoding="utf-8")

    report, problems = ai_judge.import_chat_verdicts(stream, session, load_settings())

    assert report.failed == 1
    assert "GTA 6" in problems[0]
    assert candidate.status is CandidateStatus.candidate


def test_clip_without_a_chat_verdict_is_skipped(setup: tuple, chat_queue: Path) -> None:
    session, stream, candidate = setup
    export_clip(setup)

    report, problems = ai_judge.import_chat_verdicts(stream, session, load_settings())

    assert (report.judged, problems) == ([], [])
    assert candidate.status is CandidateStatus.candidate


def test_real_contact_sheet_is_one_image(tmp_path: Path) -> None:
    import shutil
    import subprocess

    import cv2

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    from clipper.signals.visual import Box

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=10:d=10",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    sheet = ai_judge.build_contact_sheet(clip, 10.0, 5.0, Box(0, 180, 160, 180))
    image = cv2.imdecode(np.frombuffer(sheet, np.uint8), cv2.IMREAD_COLOR)

    assert image.shape[1] == ai_judge.SHEET_COLUMNS * ai_judge.SHEET_CELL_WIDTH
    assert image.shape[0] % ai_judge.SHEET_CELL_HEIGHT == 0


def test_real_frame_extraction_includes_facecam(tmp_path: Path) -> None:
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    from clipper.signals.visual import Box

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=10:d=10",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    frames = ai_judge.extract_clip_frames(clip, 10.0, 5.0, Box(0, 180, 160, 180))

    assert frames
    assert all(frame.jpeg.startswith(b"\xff\xd8") for frame in frames)
    assert any(frame.label.startswith("Facecam") for frame in frames)
