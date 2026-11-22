import logging
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from clipper import postiz, scheduler
from clipper.config import PostizChannel, Settings, StreamerConfig, load_settings
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, Upload, get_engine, init_db

KARACHI = ZoneInfo("Asia/Karachi")
# 23:00 in Karachi on Nov 21; the next slots are 23:30, then 05:00 and 07:30 on Nov 22.
NOW = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)
CHANNELS = {"A": "UC" + "A" * 22, "B": "UC" + "B" * 22}


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


@pytest.fixture
def settings() -> Settings:
    return load_settings()


def configs(allows_clipping: bool = True) -> list[StreamerConfig]:
    return [
        StreamerConfig(name=f"Streamer {key}", channel_id=channel, handle=f"streamer_{key}", allows_clipping=allows_clipping)
        for key, channel in CHANNELS.items()
    ]


def add_streams(session: Session, allows_clipping: bool = True) -> dict[str, Stream]:
    streams = {}
    for key, channel in CHANNELS.items():
        streamer = Streamer(name=f"Streamer {key}", channel_id=channel, handle=f"streamer_{key}", allows_clipping=allows_clipping)
        session.add(streamer)
        session.commit()
        stream = Stream(video_id=f"video{key * 6}", title="GTA 6", streamer_id=streamer.id)
        session.add(stream)
        session.commit()
        streams[key] = stream
    return streams


def add_approved(session: Session, stream: Stream, ai_score: int, tmp_path: Path) -> Candidate:
    video = tmp_path / f"render_{stream.id}_{ai_score}.mp4"
    video.write_bytes(b"fake video")
    candidate = Candidate(
        stream_id=stream.id, peak_t=10, start_s=0, end_s=20, total_score=0.5, ai_score=ai_score,
        title=f"Clip {ai_score} 😭", description="Bro was not ready", status=CandidateStatus.approved,
        render_path=str(video),
    )
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    return candidate


def streamer_key(session: Session, upload_row: Upload) -> int | None:
    return session.get(Stream, session.get(Candidate, upload_row.candidate_id).stream_id).streamer_id


def test_slots_are_karachi_times_stored_in_utc(engine: Engine, settings: Settings, tmp_path: Path) -> None:
    with Session(engine) as session:
        streams = add_streams(session)
        for key, score in [("A", 9), ("B", 8), ("A", 7)]:
            add_approved(session, streams[key], score, tmp_path)

        rows = scheduler.assign_slots(session, settings, now=NOW, streamers=configs())

        assert [row.publish_at for row in rows] == [
            datetime(2026, 11, 21, 18, 30, tzinfo=timezone.utc),
            datetime(2026, 11, 22, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 22, 2, 30, tzinfo=timezone.utc),
        ]
        assert [f"{row.publish_at.astimezone(KARACHI):%H:%M}" for row in rows] == ["23:30", "05:00", "07:30"]
        assert [session.get(Candidate, row.candidate_id).ai_score for row in rows] == [9, 8, 7]
        assert all(session.get(Candidate, row.candidate_id).status == CandidateStatus.scheduled for row in rows)


@pytest.mark.parametrize(("max_per_day", "expected_cap"), [(2, 2), (5, 3)], ids=["setting", "slot-count"])
def test_per_day_cap_uses_the_smaller_of_setting_and_slots(
    engine: Engine, settings: Settings, tmp_path: Path, max_per_day: int, expected_cap: int,
) -> None:
    settings.upload.max_uploads_per_day = max_per_day
    with Session(engine) as session:
        streams = add_streams(session)
        for score in range(10, 0, -1):
            add_approved(session, streams["A" if score % 2 else "B"], score, tmp_path)

        rows = scheduler.assign_slots(session, settings, now=NOW, streamers=configs())

    per_day = Counter(row.publish_at.astimezone(KARACHI).date() for row in rows)
    assert len(rows) == 10
    assert max(per_day.values()) == expected_cap


def test_same_streamer_is_never_in_back_to_back_slots(engine: Engine, settings: Settings, tmp_path: Path) -> None:
    with Session(engine) as session:
        streams = add_streams(session)
        for key, score in [("A", 10), ("A", 9), ("A", 8), ("B", 7)]:
            add_approved(session, streams[key], score, tmp_path)

        rows = scheduler.assign_slots(session, settings, now=NOW, streamers=configs())
        owners = {row.publish_at: streamer_key(session, row) for row in rows}

    grid = list(scheduler.slot_times(settings.upload, NOW.date(), 5))
    assert len(rows) == 4
    assert [owners[slot] for slot in sorted(owners)] == [streams["A"].streamer_id, streams["B"].streamer_id,
                                                         streams["A"].streamer_id, streams["A"].streamer_id]
    for earlier, later in zip(grid, grid[1:]):
        if earlier in owners and later in owners:
            assert owners[earlier] != owners[later]


def test_new_clips_avoid_the_streamer_already_in_the_previous_slot(
    engine: Engine, settings: Settings, tmp_path: Path,
) -> None:
    with Session(engine) as session:
        streams = add_streams(session)
        earlier = add_approved(session, streams["A"], 10, tmp_path)
        scheduler.assign_slots(session, settings, now=NOW, streamers=configs())
        later = add_approved(session, streams["A"], 9, tmp_path)

        rows = scheduler.assign_slots(session, settings, now=NOW, streamers=configs())

        assert session.get(Upload, 1).candidate_id == earlier.id
        assert rows[0].candidate_id == later.id
        assert rows[0].publish_at == datetime(2026, 11, 22, 2, 30, tzinfo=timezone.utc)


@pytest.mark.parametrize("linked", [True, False], ids=["no-permission", "no-streamer-row"])
def test_scheduling_refuses_clips_without_permission(
    engine: Engine, settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture, linked: bool,
) -> None:
    with Session(engine) as session:
        # Without a streamer row, refusal must happen even when the streamer has allowed clipping.
        stream = add_streams(session, allows_clipping=not linked)["A"]
        if not linked:
            stream.streamer_id = None
            session.add(stream)
            session.commit()
        candidate = add_approved(session, stream, 9, tmp_path)

        with caplog.at_level(logging.WARNING):
            rows = scheduler.assign_slots(session, settings, now=NOW, streamers=configs(allows_clipping=not linked))

        assert rows == []
        assert session.get(Candidate, candidate.id).status == CandidateStatus.approved
        assert session.exec(select(Upload)).all() == []
    assert f"Clip {candidate.id} refused" in caplog.text


def schedule_two(session: Session, settings: Settings, tmp_path: Path) -> list[Upload]:
    streams = add_streams(session)
    add_approved(session, streams["A"], 9, tmp_path)
    add_approved(session, streams["B"], 8, tmp_path)
    return scheduler.assign_slots(session, settings, now=NOW, streamers=configs())


def test_dry_run_changes_nothing_and_calls_no_one(
    engine: Engine, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []
    monkeypatch.setattr(postiz, "schedule_post", lambda *args, **kwargs: posted.append(kwargs))
    settings.postiz.enabled = True
    settings.postiz.channels = [PostizChannel(integration_id="tiktok-1", platform="tiktok")]
    client = MagicMock()
    with Session(engine) as session:
        schedule_two(session, settings, tmp_path)

        rows = scheduler.upload_due(session, settings, live=False, now=NOW, client=client, streamers=configs())

        assert len(rows) == 2
        assert all(row.status == "scheduled" and row.yt_video_id is None for row in session.exec(select(Upload)))
    assert not client.mock_calls
    assert [call["live"] for call in posted] == [False, False]


def test_only_clips_publishing_within_24_hours_are_due(engine: Engine, settings: Settings, tmp_path: Path) -> None:
    with Session(engine) as session:
        streams = add_streams(session)
        for score in range(6, 0, -1):
            add_approved(session, streams["A" if score % 2 else "B"], score, tmp_path)
        scheduler.assign_slots(session, settings, now=NOW, streamers=configs())

        rows = scheduler.upload_due(session, settings, live=False, now=NOW, streamers=configs())

    assert rows and all(NOW < row.publish_at <= NOW + timedelta(hours=24) for row in rows)
    assert len(rows) == 3


def test_live_upload_records_the_video_and_publishes(
    engine: Engine, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []
    monkeypatch.setattr(postiz, "schedule_post", lambda *args, **kwargs: posted.append(kwargs))
    settings.postiz.enabled = True
    client = MagicMock()
    client.videos.return_value.insert.return_value.next_chunk.side_effect = [(None, {"id": "vidOne"}), (None, {"id": "vidTwo"})]
    with Session(engine) as session:
        schedule_two(session, settings, tmp_path)

        rows = scheduler.upload_due(session, settings, live=True, now=NOW, client=client, streamers=configs())

        assert [row.yt_video_id for row in rows] == ["vidOne", "vidTwo"]
        assert all(row.status == "published" and row.quota_units == 1 and row.uploaded_at for row in rows)
        assert all(session.get(Candidate, row.candidate_id).status == CandidateStatus.published for row in rows)
    assert [call["live"] for call in posted] == [True, True]


def test_upload_due_stops_at_the_daily_limit(
    engine: Engine, settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    settings.upload.daily_upload_limit = 1
    client = MagicMock()
    client.videos.return_value.insert.return_value.next_chunk.return_value = (None, {"id": "onlyOne"})
    with Session(engine) as session:
        schedule_two(session, settings, tmp_path)

        with caplog.at_level(logging.WARNING):
            rows = scheduler.upload_due(session, settings, live=True, now=NOW, client=client, streamers=configs())

        assert [row.yt_video_id for row in rows] == ["onlyOne"]
        assert client.videos.return_value.insert.call_count == 1
    assert "quota used up" in caplog.text


def test_upload_due_refuses_streamers_who_withdrew_permission(
    engine: Engine, settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    client = MagicMock()
    with Session(engine) as session:
        schedule_two(session, settings, tmp_path)

        with caplog.at_level(logging.WARNING):
            rows = scheduler.upload_due(session, settings, live=True, now=NOW, client=client, streamers=configs(False))

    assert rows == []
    assert not client.mock_calls
    assert "refused" in caplog.text


def test_missed_slot_goes_back_to_approved_in_live_mode(engine: Engine, settings: Settings, tmp_path: Path) -> None:
    with Session(engine) as session:
        rows = schedule_two(session, settings, tmp_path)
        candidate_id = rows[0].candidate_id
        late = rows[0].publish_at + timedelta(minutes=1)

        client = MagicMock()
        client.videos.return_value.insert.return_value.next_chunk.return_value = (None, {"id": "second"})

        scheduler.upload_due(session, settings, live=True, now=late, client=client, streamers=configs())

        assert session.get(Candidate, candidate_id).status == CandidateStatus.approved
        assert session.exec(select(Upload).where(Upload.candidate_id == candidate_id)).first() is None
