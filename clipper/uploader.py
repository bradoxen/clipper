"""YouTube uploads with the Data API. Nothing is sent unless live=True."""

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload
from sqlmodel import Session, select

from clipper.config import PROJECT_ROOT, Settings, StreamerConfig, load_streamers
from clipper.db import Candidate, Stream, Streamer, Upload

logger = logging.getLogger(__name__)

SECRETS_DIR = PROJECT_ROOT / "data" / "secrets"
CLIENT_SECRET_PATH = SECRETS_DIR / "client_secret.json"
TOKEN_PATH = SECRETS_DIR / "token.json"
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]
# Google resets the upload quota at midnight Pacific Time.
QUOTA_TIMEZONE = ZoneInfo("America/Los_Angeles")
GAMING_CATEGORY_ID = "20"
TITLE_LIMIT = 100
DESCRIPTION_LIMIT = 5000
BASE_HASHTAGS = "#GTA6 #Shorts"
BASE_TAGS = ["GTA 6", "GTA VI", "Vice City"]
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_RETRIES = 3
# YouTube rejects titles and descriptions containing angle brackets.
FORBIDDEN_CHARACTERS = re.compile(r"[<>]")
CLIENT_SECRET_HELP = (
    f"Missing {CLIENT_SECRET_PATH}. To create it: open https://console.cloud.google.com/, "
    "create or pick a project, enable 'YouTube Data API v3' and 'YouTube Analytics API', "
    "set up the OAuth consent screen (External, add your Google account as a test user), "
    "then Credentials > Create credentials > OAuth client ID > Desktop app, download the JSON "
    f"and save it as {CLIENT_SECRET_PATH}."
)


class UploaderError(RuntimeError):
    """An upload could not be prepared or sent."""


class QuotaExceededError(UploaderError):
    """Today's YouTube upload quota is used up."""


class PermissionRefusedError(UploaderError):
    """The streamer has not allowed clipping, so the clip must not be posted."""


@dataclass(frozen=True)
class UploadPlan:
    request_body: dict[str, Any]
    video_path: Path
    video_id: str | None


def get_credentials(
    client_secret_path: Path = CLIENT_SECRET_PATH, token_path: Path = TOKEN_PATH,
) -> Any:
    """Load the saved OAuth token, refreshing it, or ask the user to sign in once in the browser."""
    credentials = None
    if token_path.is_file():
        credentials = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        if not credentials.has_scopes(SCOPES):
            credentials = None
    if credentials is not None and credentials.valid:
        return credentials
    if credentials is not None and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    else:
        if not client_secret_path.is_file():
            raise UploaderError(CLIENT_SECRET_HELP)
        flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), SCOPES)
        credentials = flow.run_local_server(port=0)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(credentials.to_json(), encoding="utf-8")
    return credentials


def build_client(credentials: Any) -> Any:
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def check_upload_allowed(
    session: Session, candidate: Candidate, streamers: Iterable[StreamerConfig] | None = None,
) -> tuple[Stream, Streamer]:
    """Refuse any clip whose streamer is unknown or has not allowed clipping in streamers.yaml."""
    stream = session.get(Stream, candidate.stream_id)
    if stream is None:
        raise PermissionRefusedError(f"Clip {candidate.id} refused: its stream is missing from the database.")
    streamer = session.get(Streamer, stream.streamer_id) if stream.streamer_id is not None else None
    if streamer is None:
        raise PermissionRefusedError(
            f"Clip {candidate.id} refused: stream {stream.video_id} is not linked to a streamer in "
            "config/streamers.yaml, so clipping permission cannot be confirmed."
        )
    configs = {config.channel_id: config for config in (load_streamers() if streamers is None else streamers)}
    config = configs.get(streamer.channel_id)
    if config is None or not config.allows_clipping or not streamer.allows_clipping:
        raise PermissionRefusedError(
            f"Clip {candidate.id} refused: {streamer.name} (@{streamer.handle}) does not have "
            "allows_clipping: true in config/streamers.yaml. Set it only after the streamer "
            "confirms clipping is allowed."
        )
    return stream, streamer


def _clean_text(text: str) -> str:
    return FORBIDDEN_CHARACTERS.sub("", text).strip()


def _utc_timestamp(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("publish_at must include a timezone")
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_description(candidate: Candidate, stream: Stream, streamer: Streamer) -> str:
    streamer_tag = "#" + re.sub(r"\W", "", streamer.name)
    credit = f"🎥 Clip from @{streamer.handle} — full stream: https://youtube.com/watch?v={stream.video_id}"
    parts = [_clean_text(candidate.description or ""), credit, f"{BASE_HASHTAGS} {streamer_tag}"]
    return "\n\n".join(part for part in parts if part)[:DESCRIPTION_LIMIT]


def build_request_body(
    candidate: Candidate, stream: Stream, streamer: Streamer, publish_at: datetime,
) -> dict[str, Any]:
    title = _clean_text(candidate.title or "")
    if not title:
        raise UploaderError(f"Clip {candidate.id} has no title from the AI judge.")
    return {
        "snippet": {
            "title": title[:TITLE_LIMIT],
            "description": build_description(candidate, stream, streamer),
            "tags": [*BASE_TAGS, streamer.name],
            "categoryId": GAMING_CATEGORY_ID,
        },
        "status": {
            # Private until publishAt; YouTube then makes it public by itself.
            "privacyStatus": "private",
            "publishAt": _utc_timestamp(publish_at),
            "selfDeclaredMadeForKids": False,
        },
    }


def quota_day_start(now: datetime) -> datetime:
    local_midnight = now.astimezone(QUOTA_TIMEZONE).replace(hour=0, minute=0, second=0, microsecond=0)
    return local_midnight.astimezone(timezone.utc)


def units_used_today(session: Session, now: datetime) -> int:
    day_start = quota_day_start(now)
    next_day_start = quota_day_start(day_start + timedelta(hours=26))
    uploads = session.exec(
        select(Upload).where(Upload.uploaded_at >= day_start, Upload.uploaded_at < next_day_start)
    ).all()
    return sum(upload.quota_units for upload in uploads)


def check_quota(session: Session, settings: Settings, now: datetime, pending_units: int = 0) -> None:
    """Raise when one more upload would go over today's limit. pending_units covers dry-run plans."""
    limit = settings.upload.daily_upload_limit
    used = units_used_today(session, now) + pending_units
    if used + settings.upload.quota_units_per_upload > limit:
        resets_at = quota_day_start(quota_day_start(now) + timedelta(hours=26))
        raise QuotaExceededError(
            f"Upload quota used up: {used} of {limit} units today. It resets at "
            f"{resets_at:%Y-%m-%d %H:%M} UTC (midnight Pacific Time)."
        )


def _send(client: Any, body: dict[str, Any], video_path: Path) -> str:
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=UPLOAD_CHUNK_BYTES, resumable=True)
    request = client.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    try:
        while response is None:
            progress, response = request.next_chunk(num_retries=UPLOAD_RETRIES)
            if progress is not None:
                logger.info("Uploaded %d%%", int(progress.progress() * 100))
    except HttpError as error:
        if b"uploadLimitExceeded" in error.content or b"quotaExceeded" in error.content:
            raise QuotaExceededError(f"YouTube refused the upload: quota exceeded ({error})") from error
        raise UploaderError(f"YouTube refused the upload: {error}") from error
    return response["id"]


def upload(
    session: Session,
    candidate: Candidate,
    publish_at: datetime,
    live: bool = False,
    client: Any = None,
    streamers: Iterable[StreamerConfig] | None = None,
) -> UploadPlan:
    """Build the videos.insert request; send it only when live is True."""
    stream, streamer = check_upload_allowed(session, candidate, streamers)
    if not candidate.render_path:
        raise UploaderError(f"Clip {candidate.id} has no rendered video.")
    video_path = Path(candidate.render_path)
    body = build_request_body(candidate, stream, streamer, publish_at)
    if not live:
        return UploadPlan(request_body=body, video_path=video_path, video_id=None)
    if not video_path.is_file():
        raise UploaderError(f"Clip {candidate.id} video not found: {video_path}")
    youtube = client if client is not None else build_client(get_credentials())
    video_id = _send(youtube, body, video_path)
    logger.info("Uploaded clip %s as https://youtube.com/shorts/%s", candidate.id, video_id)
    return UploadPlan(request_body=body, video_path=video_path, video_id=video_id)
