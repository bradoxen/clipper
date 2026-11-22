import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from clipper import postiz
from clipper.config import PostizChannel, PostizSettings

KARACHI = timezone(timedelta(hours=5))


def settings(*channels: PostizChannel) -> PostizSettings:
    return PostizSettings(enabled=True, base_url="https://api.postiz.com/public/v1/", channels=list(channels))


YOUTUBE = PostizChannel(integration_id="yt-1", platform="youtube")
TIKTOK = PostizChannel(integration_id="tt-1", platform="tiktok", settings={"privacy_level": "PUBLIC_TO_EVERYONE"})


def test_base_url_trailing_slash_is_removed() -> None:
    assert settings().base_url == "https://api.postiz.com/public/v1"


def test_plain_http_is_refused_except_locally() -> None:
    with pytest.raises(ValueError):
        PostizSettings(base_url="http://example.com/api")
    assert PostizSettings(base_url="http://localhost:5000/public/v1").base_url.startswith("http://localhost")


def test_post_body_schedules_every_channel_in_utc() -> None:
    body = postiz.build_post_body(
        settings(YOUTUBE, TIKTOK), "caption #shorts", "x" * 120,
        datetime(2026, 11, 23, 5, 0, tzinfo=KARACHI), {"id": "v1", "path": "https://u/v.mp4"},
    )

    assert body["type"] == "schedule"
    assert body["date"] == "2026-11-23T00:00:00.000Z"
    youtube, tiktok = body["posts"]
    assert youtube["integration"] == {"id": "yt-1"}
    assert youtube["value"][0] == {"content": "caption #shorts", "image": [{"id": "v1", "path": "https://u/v.mp4"}]}
    assert youtube["settings"]["__type"] == "youtube"
    assert len(youtube["settings"]["title"]) == 100
    assert tiktok["settings"] == {"__type": "tiktok", "privacy_level": "PUBLIC_TO_EVERYONE"}


def test_time_without_timezone_is_refused() -> None:
    with pytest.raises(ValueError):
        postiz.build_post_body(settings(YOUTUBE), "c", "t", datetime(2026, 11, 23), {"id": "", "path": ""})


def test_dry_run_sends_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def no_network(*_args: Any) -> None:
        raise AssertionError("network used during a dry run")

    monkeypatch.setattr(postiz, "_call", no_network)

    plan = postiz.schedule_post(
        settings(YOUTUBE), tmp_path / "short.mp4", "caption", "title",
        datetime(2026, 11, 23, tzinfo=timezone.utc),
    )

    assert plan.request_body["posts"][0]["value"][0]["image"][0]["id"] == "(uploaded video id)"


def test_live_post_uploads_first_then_schedules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(postiz.API_KEY_VARIABLE, "secret-key")
    video = tmp_path / "short.mp4"
    video.write_bytes(b"video-bytes")
    sent: list[Any] = []

    def fake_call(request: Any) -> Any:
        sent.append(request)
        if request.full_url.endswith("/upload"):
            return {"id": "media-9", "path": "https://uploads/short.mp4"}
        return [{"postId": "p1"}]

    monkeypatch.setattr(postiz, "_call", fake_call)

    postiz.schedule_post(
        settings(YOUTUBE), video, "caption", "title", datetime(2026, 11, 23, tzinfo=timezone.utc), live=True,
    )

    upload, create = sent
    assert upload.get_header("Authorization") == "secret-key"
    assert b"video-bytes" in upload.data and b'name="file"' in upload.data
    body = json.loads(create.data)
    assert body["posts"][0]["value"][0]["image"] == [{"id": "media-9", "path": "https://uploads/short.mp4"}]


def test_missing_api_key_is_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(postiz.API_KEY_VARIABLE, raising=False)
    video = tmp_path / "short.mp4"
    video.write_bytes(b"x")

    with pytest.raises(postiz.PostizError, match="POSTIZ_API_KEY"):
        postiz.schedule_post(
            settings(YOUTUBE), video, "c", "t", datetime(2026, 11, 23, tzinfo=timezone.utc), live=True,
        )


def test_no_channels_is_explained(tmp_path: Path) -> None:
    with pytest.raises(postiz.PostizError, match="No Postiz channels"):
        postiz.schedule_post(settings(), tmp_path / "s.mp4", "c", "t", datetime.now(timezone.utc))
