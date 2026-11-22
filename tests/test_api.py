from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from clipper import api, db
from clipper.config import ClipLength
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, Upload
from clipper.editor import render

VIDEO_BYTES = bytes(range(256)) * 40


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "clipper.db"
    db.init_db(path)
    return path


@pytest.fixture
def client(db_path: Path) -> TestClient:
    app = api.create_app(db_path, ClipLength(min_s=12, max_s=35))
    with TestClient(app) as test_client:
        yield test_client
    app.state.engine.dispose()


def add_clip(db_path: Path, tmp_path: Path, **overrides: Any) -> int:
    video = tmp_path / f"render_{overrides.get('ai_score', 8)}_{len(list(tmp_path.glob('*.mp4')))}.mp4"
    video.write_bytes(VIDEO_BYTES)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        streamer = Streamer(name="Streamer One", channel_id=f"UC{video.stem}", handle="one")
        session.add(streamer)
        session.commit()
        stream = Stream(streamer_id=streamer.id, video_id=f"vid_{video.stem}", title="GTA 6 day one")
        session.add(stream)
        session.commit()
        values: dict[str, Any] = {
            "stream_id": stream.id, "peak_t": 110, "start_s": 100, "end_s": 125,
            "clip_start_s": 95, "clip_end_s": 130, "total_score": 0.5, "ai_score": 8,
            "category": "rage_fail", "hook": "He lost it", "title": "GTA 6 rage",
            "description": "desc", "transcript": "no way", "status": CandidateStatus.rendered,
            "render_path": str(video),
        }
        values.update(overrides)
        candidate = Candidate(**values)
        session.add(candidate)
        session.commit()
        candidate_id = candidate.id
    engine.dispose()
    return candidate_id


def read_clip(db_path: Path, candidate_id: int) -> Candidate:
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        candidate = session.get(Candidate, candidate_id)
    engine.dispose()
    return candidate


@pytest.fixture
def fake_render(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, float, str | None]]:
    calls: list[tuple[float, float, str | None]] = []

    def render_final(candidate: Candidate, _stream: Stream, session: Session) -> Path:
        calls.append((candidate.start_s, candidate.end_s, candidate.hook))
        session.add(candidate)
        session.commit()
        return Path(candidate.render_path)

    monkeypatch.setattr(render, "render_final", render_final)
    return calls


def test_list_clips_filters_by_status_and_sorts_by_score(
    client: TestClient, db_path: Path, tmp_path: Path
) -> None:
    low = add_clip(db_path, tmp_path, ai_score=6)
    high = add_clip(db_path, tmp_path, ai_score=9)
    add_clip(db_path, tmp_path, ai_score=10, status=CandidateStatus.approved)

    response = client.get("/clips", params={"status": "rendered"})

    assert response.status_code == 200
    clips = response.json()
    assert [clip["id"] for clip in clips] == [high, low]
    assert clips[0]["streamer"] == "Streamer One"
    assert clips[0]["stream_title"] == "GTA 6 day one"
    assert clips[0]["length_s"] == 25
    assert clips[0]["video_url"].startswith(f"/media/{high}?v=")
    assert clips[0]["rendering"] is False


def test_list_clips_rejects_unknown_status(client: TestClient) -> None:
    assert client.get("/clips", params={"status": "nonsense"}).status_code == 422


def test_media_supports_range_requests(client: TestClient, db_path: Path, tmp_path: Path) -> None:
    clip_id = add_clip(db_path, tmp_path)

    full = client.get(f"/media/{clip_id}")
    partial = client.get(f"/media/{clip_id}", headers={"Range": "bytes=100-199"})

    assert full.status_code == 200
    assert full.headers["content-type"] == "video/mp4"
    assert full.content == VIDEO_BYTES
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 100-199/{len(VIDEO_BYTES)}"
    assert partial.content == VIDEO_BYTES[100:200]


def test_media_is_404_without_a_render(client: TestClient, db_path: Path, tmp_path: Path) -> None:
    clip_id = add_clip(db_path, tmp_path, render_path=None, status=CandidateStatus.ai_passed)

    assert client.get(f"/media/{clip_id}").status_code == 404
    assert client.get("/media/999").status_code == 404


def test_approve_and_reject_change_status(client: TestClient, db_path: Path, tmp_path: Path) -> None:
    clip_id = add_clip(db_path, tmp_path)

    assert client.post(f"/clips/{clip_id}/approve").json()["status"] == "approved"
    assert read_clip(db_path, clip_id).status is CandidateStatus.approved
    assert client.post(f"/clips/{clip_id}/reject").json()["status"] == "rejected"
    assert read_clip(db_path, clip_id).status is CandidateStatus.rejected


def test_cannot_approve_a_clip_that_is_already_scheduled(
    client: TestClient, db_path: Path, tmp_path: Path
) -> None:
    clip_id = add_clip(db_path, tmp_path, status=CandidateStatus.scheduled)

    assert client.post(f"/clips/{clip_id}/approve").status_code == 409
    assert client.post("/clips/999/approve").status_code == 404


def test_patch_edits_text_without_rerender(
    client: TestClient, db_path: Path, tmp_path: Path, fake_render: list[Any]
) -> None:
    clip_id = add_clip(db_path, tmp_path)

    response = client.patch(f"/clips/{clip_id}", json={"title": "  New title 😂 ", "description": "Fresh"})

    assert response.status_code == 200
    saved = read_clip(db_path, clip_id)
    assert (saved.title, saved.description, saved.hook) == ("New title 😂", "Fresh", "He lost it")
    assert fake_render == []


def test_patch_hook_rerenders_the_short(
    client: TestClient, db_path: Path, tmp_path: Path, fake_render: list[Any]
) -> None:
    clip_id = add_clip(db_path, tmp_path, status=CandidateStatus.approved)

    response = client.patch(f"/clips/{clip_id}", json={"hook": "HE JUMPED"})

    assert response.status_code == 200
    assert fake_render == [(100, 125, "HE JUMPED")]
    assert read_clip(db_path, clip_id).status is CandidateStatus.rendered


@pytest.mark.parametrize(
    "body",
    [{"title": ""}, {"title": "x" * 101}, {"hook": "one two three four five six"}, {"description": "<b>"}],
)
def test_patch_rejects_invalid_text(client: TestClient, db_path: Path, tmp_path: Path, body: dict[str, str]) -> None:
    clip_id = add_clip(db_path, tmp_path)

    assert client.patch(f"/clips/{clip_id}", json=body).status_code == 422


def test_retrim_moves_edges_and_rerenders(
    client: TestClient, db_path: Path, tmp_path: Path, fake_render: list[Any]
) -> None:
    clip_id = add_clip(db_path, tmp_path, status=CandidateStatus.approved)

    response = client.post(f"/clips/{clip_id}/retrim", json={"start_delta": -2, "end_delta": 2})

    assert response.status_code == 202
    assert fake_render == [(98, 127, "He lost it")]
    saved = read_clip(db_path, clip_id)
    assert (saved.start_s, saved.end_s, saved.status) == (98, 127, CandidateStatus.rendered)
    assert client.get(f"/clips/{clip_id}").json()["rendering"] is False


def test_retrim_stays_inside_the_downloaded_clip(
    client: TestClient, db_path: Path, tmp_path: Path, fake_render: list[Any]
) -> None:
    clip_id = add_clip(db_path, tmp_path, start_s=96)

    client.post(f"/clips/{clip_id}/retrim", json={"start_delta": -2})

    assert fake_render == [(95, 125, "He lost it")]


@pytest.mark.parametrize(
    ("overrides", "body"),
    [
        ({"start_s": 95}, {"start_delta": -2}),
        ({"start_s": 100, "end_s": 112}, {"end_delta": -2}),
        ({"start_s": 95, "end_s": 130, "clip_end_s": 140}, {"end_delta": 2}),
    ],
)
def test_retrim_refuses_moves_that_break_the_limits(
    client: TestClient, db_path: Path, tmp_path: Path, fake_render: list[Any],
    overrides: dict[str, float], body: dict[str, float],
) -> None:
    clip_id = add_clip(db_path, tmp_path, **overrides)

    assert client.post(f"/clips/{clip_id}/retrim", json=body).status_code == 422
    assert fake_render == []


def test_failed_retrim_keeps_the_old_range_and_reports_the_error(
    client: TestClient, db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_id = add_clip(db_path, tmp_path)

    def broken_render(*_args: Any) -> Path:
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(render, "render_final", broken_render)

    client.post(f"/clips/{clip_id}/retrim", json={"end_delta": 2})

    saved = read_clip(db_path, clip_id)
    assert (saved.start_s, saved.end_s) == (100, 125)
    assert client.get(f"/clips/{clip_id}").json()["render_error"] == "ffmpeg failed"


def test_retrim_refuses_a_clip_that_is_already_rendering(
    client: TestClient, db_path: Path, tmp_path: Path
) -> None:
    clip_id = add_clip(db_path, tmp_path)
    client.app.state.render_jobs.active.add(clip_id)

    assert client.post(f"/clips/{clip_id}/retrim", json={"end_delta": 2}).status_code == 409
    assert client.post(f"/clips/{clip_id}/approve").status_code == 409


def test_schedule_lists_upcoming_uploads_in_order(client: TestClient, db_path: Path, tmp_path: Path) -> None:
    first = add_clip(db_path, tmp_path, status=CandidateStatus.scheduled)
    second = add_clip(db_path, tmp_path, status=CandidateStatus.scheduled)
    old = add_clip(db_path, tmp_path, status=CandidateStatus.published)
    now = datetime.now(timezone.utc)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        session.add_all(
            [
                Upload(candidate_id=second, publish_at=now + timedelta(days=2), status="scheduled"),
                Upload(candidate_id=first, publish_at=now + timedelta(hours=3), status="scheduled",
                       yt_video_id="abc"),
                Upload(candidate_id=old, publish_at=now - timedelta(days=1), status="published"),
            ]
        )
        session.commit()
    engine.dispose()

    schedule = client.get("/schedule").json()

    assert [row["candidate_id"] for row in schedule] == [first, second]
    assert schedule[0]["yt_video_id"] == "abc"
    assert datetime.fromisoformat(schedule[0]["publish_at"]).tzinfo is not None


def test_stats_counts_every_status(client: TestClient, db_path: Path, tmp_path: Path) -> None:
    add_clip(db_path, tmp_path)
    add_clip(db_path, tmp_path)
    add_clip(db_path, tmp_path, status=CandidateStatus.approved)

    stats = client.get("/stats").json()

    assert stats["rendered"] == 2 and stats["approved"] == 1 and stats["published"] == 0
    assert set(stats) == {status.value for status in CandidateStatus}


def test_serve_command_runs_the_api(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn
    from typer.testing import CliRunner

    from clipper.cli import app as cli_app

    received: dict[str, Any] = {}
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(uvicorn, "run", lambda review_app, host, port: received.update(app=review_app, port=port))

    result = CliRunner().invoke(cli_app, ["serve", "--port", "8123"])

    assert result.exit_code == 0, result.output
    assert received["port"] == 8123
    with TestClient(received["app"]) as served:
        assert served.get("/stats").status_code == 200
    received["app"].state.engine.dispose()


def test_cors_allows_the_dashboard(client: TestClient) -> None:
    response = client.get("/stats", headers={"Origin": "http://localhost:3000"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
