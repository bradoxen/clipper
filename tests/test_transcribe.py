import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session

from clipper import transcribe
from clipper.config import load_settings
from clipper.db import Candidate, CandidateStatus, Stream, get_engine, init_db


class FakeModel:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.languages: list[str | None] = []
        self.detected = {"a.mp4": ("hi", 0.7), "b.mp4": ("pa", 0.4), "c.mp4": ("en", 0.97)}

    def transcribe(self, path: str, **options: Any) -> tuple[Iterator[Any], Any]:
        if self.error:
            raise self.error
        language, probability = self.detected.get(Path(path).name, ("hi", 0.8))
        info = SimpleNamespace(language=language, language_probability=probability)
        if "language" not in options:
            return iter(()), info
        assert options["word_timestamps"] and options["vad_filter"]
        assert options["condition_on_previous_text"] is False
        assert options["temperature"] == 0.0
        self.languages.append(options["language"])
        words = [
            SimpleNamespace(word=" bhai", start=1.0, end=1.4),
            SimpleNamespace(word=" ", start=1.4, end=1.5),
            SimpleNamespace(word=" kya", start=1.5, end=1.9),
        ]
        return iter([SimpleNamespace(words=words)]), info


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, FakeModel]]:
    created: list[tuple[str, str, FakeModel]] = []

    def create(_size: str, device: str, compute_type: str) -> FakeModel:
        model = FakeModel()
        created.append((device, compute_type, model))
        return model

    monkeypatch.setattr(transcribe, "_create_model", create)
    monkeypatch.setattr(transcribe, "_has_gpu", lambda: False)
    return created


def test_processor_uses_int8(fake_models: list) -> None:
    transcribe.Transcriber("medium")

    assert fake_models[0][:2] == ("cpu", "int8")


def test_graphics_card_uses_float16(fake_models: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transcribe, "_has_gpu", lambda: True)

    assert transcribe.Transcriber("medium").using_gpu is True
    assert fake_models[0][:2] == ("cuda", "float16")


def test_unsupported_graphics_card_falls_back_when_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    devices: list[str] = []

    def create(_size: str, device: str, _compute: str) -> FakeModel:
        devices.append(device)
        if device == "cuda":
            raise ValueError("float16 is not supported")
        return FakeModel()

    monkeypatch.setattr(transcribe, "_create_model", create)
    monkeypatch.setattr(transcribe, "_has_gpu", lambda: True)

    assert transcribe.Transcriber("medium").using_gpu is False
    assert devices == ["cuda", "cpu"]


def test_graphics_card_failure_falls_back_to_processor(
    fake_models: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(transcribe, "_has_gpu", lambda: True)
    transcriber = transcribe.Transcriber("medium")
    transcriber.model.error = RuntimeError("Library cublas64_12.dll is not found")

    words = transcriber.transcribe(tmp_path / "clip.mp4", "hi")

    assert [word["word"] for word in words] == ["bhai", "kya"]
    assert transcriber.using_gpu is False
    assert fake_models[-1][:2] == ("cpu", "int8")


def test_other_errors_are_not_hidden(fake_models: list, tmp_path: Path) -> None:
    transcriber = transcribe.Transcriber("medium")
    transcriber.model.error = RuntimeError("bad audio")

    with pytest.raises(RuntimeError, match="bad audio"):
        transcriber.transcribe(tmp_path / "clip.mp4", "hi")


def test_repetition_loops_are_removed() -> None:
    def make(text: str) -> dict[str, Any]:
        return {"word": text, "start": 0.0, "end": 0.1}

    words = [make("bhai")] + [make("papi")] * 8 + [make("गूवूवूवूवूवूवूवू"), make("x" * 30), make("go")]

    cleaned = transcribe.remove_repetition_loops(words)

    assert [word["word"] for word in cleaned] == ["bhai", "papi", "papi", "papi", "go"]


def test_stream_language_is_decided_by_weighted_vote() -> None:
    detections = [("hi", 0.7), ("pa", 0.4), ("hi", 0.6), ("en", 0.9)]

    assert transcribe.choose_stream_language(detections) == "hi"
    assert transcribe.choose_stream_language([]) is None


@pytest.mark.parametrize(
    ("detected", "probability", "expected"),
    [("pa", 0.4, "hi"), ("en", 0.97, "en"), ("hi", 0.5, "hi"), ("ur", 0.5, "hi")],
)
def test_unsure_clips_use_the_stream_language(
    detected: str, probability: float, expected: str
) -> None:
    assert transcribe.language_for_clip(detected, probability, "hi") == expected


def test_words_are_saved_next_to_the_clip_and_reused(fake_models: list, tmp_path: Path) -> None:
    clip = tmp_path / "95_138.5.mp4"
    transcriber = transcribe.Transcriber("medium")

    first = transcribe.transcribe_clip(clip, transcriber, "hi")
    second = transcribe.transcribe_clip(clip, transcriber, "hi")

    assert first == second == [
        {"word": "bhai", "start": 1.0, "end": 1.4},
        {"word": "kya", "start": 1.5, "end": 1.9},
    ]
    assert transcriber.model.languages == ["hi"]
    assert transcribe.load_transcript(tmp_path / "95_138.5.words.json")[1] == "hi"


def test_transcripts_from_an_older_model_are_replaced(fake_models: list, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    (tmp_path / "clip.words.json").write_text(
        json.dumps({"language": "pa", "words": [{"word": "old", "start": 0, "end": 1}]}),
        encoding="utf-8",
    )

    words = transcribe.transcribe_clip(clip, transcribe.Transcriber("medium"), "hi")

    assert words[0]["word"] == "bhai"


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


def add_candidate(session: Session, stream: Stream, clip: Path, **fields: Any) -> Candidate:
    candidate = Candidate(
        stream_id=stream.id, peak_t=len(str(clip)), start_s=0, end_s=30, total_score=1,
        raw_clip_path=str(clip), **fields,
    )
    session.add(candidate)
    session.commit()
    return candidate


def test_only_usable_clips_are_transcribed_with_the_right_language(
    engine: Engine, tmp_path: Path, fake_models: list
) -> None:
    with Session(engine) as session:
        stream = Stream(video_id="abc12345678", title="t", duration_s=100.0)
        session.add(stream)
        session.commit()
        unsure = add_candidate(session, stream, tmp_path / "b.mp4")
        usual = add_candidate(session, stream, tmp_path / "a.mp4")
        another = add_candidate(session, stream, tmp_path / "f.mp4")
        english = add_candidate(session, stream, tmp_path / "c.mp4")
        rejected = add_candidate(session, stream, tmp_path / "d.mp4", rejection_reason="music")
        judged = add_candidate(session, stream, tmp_path / "e.mp4", status=CandidateStatus.ai_passed)
        settings = load_settings()

        assert transcribe.transcribe_candidates(stream, session, settings) == 4
        assert transcribe.transcribe_candidates(stream, session, settings) == 0

        def language_of(row: Candidate) -> str:
            return transcribe.load_transcript(Path(row.words_path))[1]

        assert language_of(unsure) == "hi"
        assert language_of(usual) == "hi"
        assert language_of(another) == "hi"
        assert language_of(english) == "en"
        assert unsure.transcript == "bhai kya"
        assert rejected.transcript is None and judged.transcript is None
        assert stream.status == "transcribed"
