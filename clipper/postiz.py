"""Cross-posting through Postiz (https://github.com/gitroomhq/postiz-app), cloud or self-hosted."""

import json
import logging
import mimetypes
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from clipper import downloader
from clipper.config import PostizChannel, PostizSettings

logger = logging.getLogger(__name__)

API_KEY_VARIABLE = "POSTIZ_API_KEY"
REQUEST_TIMEOUT_S = 300
YOUTUBE_TITLE_LIMIT = 100


class PostizError(RuntimeError):
    """Postiz is not set up or rejected a request."""


@dataclass(frozen=True)
class PostPlan:
    request_body: dict[str, Any]
    video_path: Path


def api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE)
    if not key:
        raise PostizError(f"{API_KEY_VARIABLE} is not set.")
    return key


def _call(request: Request) -> Any:
    def send() -> Any:
        with urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))

    return downloader.with_retries(send, f"Postiz {request.get_method()} {request.full_url}")


def _multipart_body(path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
        f"Content-Type: {media_type}\r\n\r\n"
    ).encode("utf-8")
    return head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8"), boundary


def upload_video(settings: PostizSettings, path: Path) -> dict[str, str]:
    """Upload first: Postiz rejects post bodies over 50 MB, so media is referenced by id."""
    body, boundary = _multipart_body(path)
    request = Request(
        f"{settings.base_url}/upload", data=body, method="POST",
        headers={"Authorization": api_key(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    uploaded = _call(request)
    return {"id": uploaded["id"], "path": uploaded["path"]}


def channel_settings(channel: PostizChannel, title: str) -> dict[str, Any]:
    if channel.platform == "youtube":
        return {
            "__type": "youtube",
            "title": title[:YOUTUBE_TITLE_LIMIT],
            "type": "public",
            "selfDeclaredMadeForKids": "no",
            **channel.settings,
        }
    return {"__type": channel.platform, **channel.settings}


def build_post_body(
    settings: PostizSettings, caption: str, title: str, publish_at: datetime, media: dict[str, str],
) -> dict[str, Any]:
    if publish_at.tzinfo is None:
        raise ValueError("publish_at must include a timezone")
    utc_time = publish_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return {
        "type": "schedule",
        "date": utc_time,
        "shortLink": False,
        "tags": [],
        "posts": [
            {
                "integration": {"id": channel.integration_id},
                "value": [{"content": caption, "image": [media]}],
                "settings": channel_settings(channel, title),
            }
            for channel in settings.channels
        ],
    }


def schedule_post(
    settings: PostizSettings, video_path: Path, caption: str, title: str,
    publish_at: datetime, live: bool = False,
) -> PostPlan:
    """Schedule one Short on every configured channel. Without live=True nothing is sent."""
    if not settings.channels:
        raise PostizError("No Postiz channels are configured in settings.yaml")
    placeholder = {"id": "(uploaded video id)", "path": "(uploaded video address)"}
    media = upload_video(settings, video_path) if live else placeholder
    body = build_post_body(settings, caption, title, publish_at, media)
    if live:
        request = Request(
            f"{settings.base_url}/posts", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": api_key(), "Content-Type": "application/json"},
        )
        _call(request)
        logger.info("Scheduled on %d Postiz channels", len(settings.channels))
    return PostPlan(request_body=body, video_path=video_path)


def list_channels(settings: PostizSettings) -> list[dict[str, Any]]:
    request = Request(f"{settings.base_url}/integrations", headers={"Authorization": api_key()})
    return _call(request)
