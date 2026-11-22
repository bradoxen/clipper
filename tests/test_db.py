from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, StatementError
from sqlmodel import Session, select

from clipper.db import (
    Candidate,
    CandidateStatus,
    Metric,
    Stream,
    Streamer,
    Upload,
    get_engine,
    init_db,
)


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    db_path = init_db(tmp_path / "test.db")
    database_engine = get_engine(db_path)
    yield database_engine
    database_engine.dispose()


def add_stream(session: Session, video_id: str = "abc123") -> Stream:
    stream = Stream(video_id=video_id, title="GTA 6 first playthrough")
    session.add(stream)
    session.commit()
    session.refresh(stream)
    return stream


def add_candidate(session: Session, stream_id: int) -> Candidate:
    candidate = Candidate(
        stream_id=stream_id,
        peak_t=125.0,
        start_s=100.0,
        end_s=133.0,
        total_score=0.8,
        signal_scores={"loudness": 0.5},
    )
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    return candidate


def test_init_db_creates_parent_folder_and_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "nested folder" / "clipper.db"

    assert init_db(db_path) == db_path
    assert db_path.is_file()

    engine = get_engine(db_path)
    table_names = set(inspect(engine).get_table_names())
    engine.dispose()
    assert table_names == {"streamer", "stream", "candidate", "upload", "metric"}


def test_init_db_keeps_existing_data(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "clipper.db")
    engine = get_engine(db_path)
    with Session(engine) as session:
        add_stream(session)
    engine.dispose()

    init_db(db_path)

    engine = get_engine(db_path)
    with Session(engine) as session:
        assert len(session.exec(select(Stream)).all()) == 1
    engine.dispose()


def test_full_record_chain_round_trips(engine: Engine) -> None:
    publish_at = datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc)
    with Session(engine) as session:
        streamer = Streamer(
            name="Someone",
            channel_id="UCPLACEHOLDER00000000001",
            handle="someone",
            facecam_crop={"x": 0, "y": 0, "w": 480, "h": 270},
        )
        session.add(streamer)
        stream = add_stream(session)
        candidate = add_candidate(session, stream.id)
        upload = Upload(candidate_id=candidate.id, publish_at=publish_at)
        session.add(upload)
        session.commit()
        session.refresh(upload)
        session.add(Metric(upload_id=upload.id, views=10, avg_view_pct=80.5, likes=2, shares=1))
        session.commit()

    with Session(engine) as session:
        saved_streamer = session.exec(select(Streamer)).one()
        saved_candidate = session.exec(select(Candidate)).one()
        saved_upload = session.exec(select(Upload)).one()
        saved_metric = session.exec(select(Metric)).one()

    assert saved_streamer.facecam_crop == {"x": 0, "y": 0, "w": 480, "h": 270}
    assert saved_streamer.detected_facecam is None
    assert saved_candidate.status is CandidateStatus.candidate
    assert saved_candidate.signal_scores == {"loudness": 0.5}
    assert saved_upload.publish_at == publish_at
    assert saved_metric.shares == 1
    assert saved_metric.fetched_at.tzinfo is not None


def test_candidate_statuses_match_the_documented_lifecycle() -> None:
    assert [status.value for status in CandidateStatus] == [
        "candidate", "ai_rejected", "ai_passed", "rendered",
        "approved", "rejected", "scheduled", "published",
    ]


def test_unknown_candidate_status_is_rejected(engine: Engine) -> None:
    with Session(engine) as session:
        stream = add_stream(session)
        candidate = add_candidate(session, stream.id)
        candidate.status = "made_up"
        session.add(candidate)
        with pytest.raises(StatementError):
            session.commit()


def test_video_id_must_be_unique(engine: Engine) -> None:
    with Session(engine) as session:
        add_stream(session)
        with pytest.raises(IntegrityError):
            add_stream(session)


def test_clip_cannot_have_two_uploads(engine: Engine) -> None:
    publish_at = datetime(2026, 11, 20, tzinfo=timezone.utc)
    with Session(engine) as session:
        stream = add_stream(session)
        candidate = add_candidate(session, stream.id)
        session.add(Upload(candidate_id=candidate.id, publish_at=publish_at))
        session.commit()
        session.add(Upload(candidate_id=candidate.id, publish_at=publish_at))
        with pytest.raises(IntegrityError):
            session.commit()


def test_candidate_requires_an_existing_stream(engine: Engine) -> None:
    with Session(engine) as session:
        session.add(Candidate(stream_id=999, peak_t=1, start_s=0, end_s=9, total_score=0.1))
        with pytest.raises(IntegrityError):
            session.commit()


def test_publish_time_is_converted_to_utc(engine: Engine) -> None:
    karachi = timezone(timedelta(hours=5))
    with Session(engine) as session:
        stream = add_stream(session)
        candidate = add_candidate(session, stream.id)
        publish_at = datetime(2026, 11, 20, 5, 0, tzinfo=karachi)
        session.add(Upload(candidate_id=candidate.id, publish_at=publish_at))
        session.commit()

    with Session(engine) as session:
        saved = session.exec(select(Upload)).one()

    assert saved.publish_at == datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc)
    assert saved.publish_at.utcoffset() == timedelta(0)


def test_time_without_timezone_is_rejected(engine: Engine) -> None:
    with Session(engine) as session:
        stream = add_stream(session)
        candidate = add_candidate(session, stream.id)
        session.add(Upload(candidate_id=candidate.id, publish_at=datetime(2026, 11, 20, 5, 0)))
        with pytest.raises(StatementError):
            session.commit()
