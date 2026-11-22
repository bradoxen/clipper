from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from clipper import downloader, moments
from clipper.db import Candidate, CandidateStatus, Stream, get_engine, init_db


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("754.5", 754.5), ("12:34", 754.0), ("1:02:03", 3723.0), ("01:02:03.5", 3723.5)],
)
def test_timestamps_in_common_formats(text: str, seconds: float) -> None:
    assert moments.parse_timestamp(text) == seconds


@pytest.mark.parametrize("text", ["abc", "-5", "1:2:3:4", ""])
def test_bad_timestamps_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        moments.parse_timestamp(text)


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    engine: Engine = get_engine(init_db(tmp_path / "test.db"))
    requested: list[tuple[float, float]] = []

    def fake_register(session: Session, _url: str) -> Stream:
        stream = session.exec(select(Stream)).first()
        if stream is None:
            stream = Stream(video_id="qSyo5d-dVzA", title="GTA 6", duration_s=1000.0)
            session.add(stream)
            session.commit()
            session.refresh(stream)
        return stream

    def fake_segment(_stream: Stream, start: float, end: float) -> Path:
        requested.append((start, end))
        return tmp_path / f"{start}_{end}.mp4"

    monkeypatch.setattr(downloader, "register_stream", fake_register)
    monkeypatch.setattr(downloader, "download_segment", fake_segment)
    with Session(engine) as database_session:
        database_session.info["requested"] = requested
        yield database_session
    engine.dispose()


def test_moment_becomes_a_candidate_with_a_padded_clip(session: Session) -> None:
    candidate = moments.add_moment(session, "https://youtu.be/qSyo5d-dVzA", 100.0, 125.0)

    assert candidate.status is CandidateStatus.candidate
    assert (candidate.start_s, candidate.end_s) == (100.0, 125.0)
    assert (candidate.clip_start_s, candidate.clip_end_s) == (95.0, 130.0)
    assert candidate.raw_clip_path.endswith("95.0_130.0.mp4")
    assert session.info["requested"] == [(95.0, 130.0)]


def test_padding_stays_inside_the_stream(session: Session) -> None:
    candidate = moments.add_moment(session, "https://youtu.be/qSyo5d-dVzA", 2.0, 998.0)

    assert (candidate.clip_start_s, candidate.clip_end_s) == (0.0, 1000.0)


def test_adding_the_same_moment_twice_reuses_it(session: Session) -> None:
    first = moments.add_moment(session, "https://youtu.be/qSyo5d-dVzA", 100.0, 125.0)
    second = moments.add_moment(session, "https://youtu.be/qSyo5d-dVzA", 100.0, 125.0)

    assert first.id == second.id
    assert len(session.exec(select(Candidate)).all()) == 1


@pytest.mark.parametrize(("start", "end"), [(50.0, 40.0), (990.0, 1010.0)])
def test_impossible_ranges_are_refused(session: Session, start: float, end: float) -> None:
    with pytest.raises(ValueError):
        moments.add_moment(session, "https://youtu.be/qSyo5d-dVzA", start, end)
