import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from google.oauth2.credentials import Credentials
from sqlalchemy.engine import Engine
from sqlmodel import Session

from clipper import uploader
from clipper.config import StreamerConfig, load_settings
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, Upload, get_engine, init_db

CHANNEL_ID = "UCWsDFcIhY2DBi3GB5uykGXA"
PUBLISH_AT = datetime(2026, 11, 23, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


def streamer_config(allows_clipping: bool = True) -> StreamerConfig:
    return StreamerConfig(
        name="IShowSpeed", channel_id=CHANNEL_ID, handle="IShowSpeed", allows_clipping=allows_clipping,
    )


def add_clip(session: Session, tmp_path: Path, allows_clipping: bool = True, linked: bool = True) -> Candidate:
    streamer = Streamer(name="IShowSpeed", channel_id=CHANNEL_ID, handle="IShowSpeed", allows_clipping=allows_clipping)
    session.add(streamer)
    session.commit()
    stream = Stream(video_id="hwSg39yIBGU", title="GTA 6 day 1", streamer_id=streamer.id if linked else None)
    session.add(stream)
    session.commit()
    video = tmp_path / "short.mp4"
    video.write_bytes(b"fake video")
    candidate = Candidate(
        stream_id=stream.id, peak_t=10, start_s=0, end_s=20, total_score=0.9, ai_score=9,
        title="Speed got jumped 😭💀", description="He did NOT see that coming", status=CandidateStatus.approved,
        render_path=str(video),
    )
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    return candidate


def test_dry_run_builds_the_request_body_without_calling_google(engine: Engine, tmp_path: Path) -> None:
    client = MagicMock()
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path)
        plan = uploader.upload(session, candidate, PUBLISH_AT, live=False, client=client, streamers=[streamer_config()])

    assert plan.video_id is None
    assert plan.video_path == tmp_path / "short.mp4"
    assert plan.request_body == {
        "snippet": {
            "title": "Speed got jumped 😭💀",
            "description": (
                "He did NOT see that coming\n\n"
                "🎥 Clip from @IShowSpeed — full stream: https://youtube.com/watch?v=hwSg39yIBGU\n\n"
                "#GTA6 #Shorts #IShowSpeed"
            ),
            "tags": ["GTA 6", "GTA VI", "Vice City", "IShowSpeed"],
            "categoryId": "20",
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": "2026-11-23T00:00:00Z",
            "selfDeclaredMadeForKids": False,
        },
    }
    client.assert_not_called()
    assert not client.mock_calls


def test_title_has_no_shorts_suffix_and_drops_angle_brackets(engine: Engine, tmp_path: Path) -> None:
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path)
        candidate.title = "<Speed> " + "x" * 120
        plan = uploader.upload(session, candidate, PUBLISH_AT, streamers=[streamer_config()])

    title = plan.request_body["snippet"]["title"]
    assert len(title) == 100 and "<" not in title and "#shorts" not in title.casefold()


def test_live_upload_sends_a_resumable_insert(engine: Engine, tmp_path: Path) -> None:
    client = MagicMock()
    request = client.videos.return_value.insert.return_value
    request.next_chunk.return_value = (None, {"id": "newVideo123"})
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path)
        plan = uploader.upload(session, candidate, PUBLISH_AT, live=True, client=client, streamers=[streamer_config()])

    assert plan.video_id == "newVideo123"
    insert_call = client.videos.return_value.insert.call_args
    assert insert_call.kwargs["part"] == "snippet,status"
    assert insert_call.kwargs["body"] == plan.request_body
    assert insert_call.kwargs["media_body"].resumable()


@pytest.mark.parametrize(
    ("allows_in_yaml", "linked"), [(False, True), (True, False)], ids=["no-permission", "no-streamer-row"],
)
def test_refuses_clips_without_confirmed_permission(
    engine: Engine, tmp_path: Path, allows_in_yaml: bool, linked: bool,
) -> None:
    client = MagicMock()
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path, linked=linked)
        with pytest.raises(uploader.PermissionRefusedError, match="refused"):
            uploader.upload(session, candidate, PUBLISH_AT, live=True, client=client, streamers=[streamer_config(allows_in_yaml)])
    assert not client.mock_calls


def test_real_streamers_file_refuses_every_current_streamer(engine: Engine, tmp_path: Path) -> None:
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path)
        with pytest.raises(uploader.PermissionRefusedError, match="allows_clipping: true"):
            uploader.upload(session, candidate, PUBLISH_AT)


def test_quota_day_follows_pacific_time(engine: Engine, tmp_path: Path) -> None:
    settings = load_settings()
    settings.upload.daily_upload_limit = 2
    with Session(engine) as session:
        candidate = add_clip(session, tmp_path)
        # 07:30 UTC on Nov 22 is still Nov 21 in Los Angeles, so it belongs to yesterday's quota.
        session.add(Upload(candidate_id=candidate.id, publish_at=PUBLISH_AT, quota_units=1,
                           uploaded_at=datetime(2026, 11, 22, 7, 30, tzinfo=timezone.utc)))
        session.commit()
        now = datetime(2026, 11, 22, 9, 0, tzinfo=timezone.utc)

        assert uploader.units_used_today(session, now) == 0
        uploader.check_quota(session, settings, now, pending_units=1)
        with pytest.raises(uploader.QuotaExceededError, match="midnight Pacific"):
            uploader.check_quota(session, settings, now, pending_units=2)
        assert uploader.units_used_today(session, datetime(2026, 11, 22, 7, 59, tzinfo=timezone.utc)) == 1


def test_missing_client_secret_explains_how_to_get_it(tmp_path: Path) -> None:
    with pytest.raises(uploader.UploaderError, match="console.cloud.google.com"):
        uploader.get_credentials(tmp_path / "client_secret.json", tmp_path / "token.json")


def write_token(path: Path, expiry: str) -> Path:
    path.write_text(json.dumps({
        "token": "access", "refresh_token": "refresh", "client_id": "id", "client_secret": "secret",
        "scopes": uploader.SCOPES, "expiry": expiry,
    }), encoding="utf-8")
    return path


def test_saved_token_is_used_without_signing_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Credentials, "refresh", MagicMock(side_effect=AssertionError("no network")))
    token = write_token(tmp_path / "token.json", "2999-01-01T00:00:00Z")

    credentials = uploader.get_credentials(tmp_path / "missing_client.json", token)

    assert credentials.token == "access"


def test_expired_token_is_refreshed_and_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_refresh(credentials: Credentials, _request: object) -> None:
        credentials.token = "fresh"
        credentials.expiry = datetime(2999, 1, 1)

    monkeypatch.setattr(Credentials, "refresh", fake_refresh)
    token = write_token(tmp_path / "token.json", "2000-01-01T00:00:00Z")

    credentials = uploader.get_credentials(tmp_path / "missing_client.json", token)

    assert credentials.token == "fresh"
    assert json.loads(token.read_text(encoding="utf-8"))["token"] == "fresh"
