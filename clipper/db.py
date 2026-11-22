from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, DateTime, event
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.engine import URL, Engine
from sqlalchemy.types import TypeDecorator
from sqlmodel import Field, SQLModel, create_engine

from clipper.config import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "clipper.db"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UtcDateTime(TypeDecorator):
    """Stores UTC and returns timezone-aware values, because SQLite drops timezones."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Datetimes must be timezone-aware")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc)


class CandidateStatus(str, Enum):
    candidate = "candidate"
    ai_rejected = "ai_rejected"
    ai_passed = "ai_passed"
    rendered = "rendered"
    approved = "approved"
    rejected = "rejected"
    scheduled = "scheduled"
    published = "published"


class Streamer(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    channel_id: str = Field(unique=True, index=True)
    handle: str
    allows_clipping: bool = False
    facecam_crop: dict[str, int] | None = Field(default=None, sa_type=JSON(none_as_null=True))
    detected_facecam: dict[str, int] | None = Field(default=None, sa_type=JSON(none_as_null=True))
    notes: str = ""


class Stream(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    # Optional because `process <url>` can target a channel not listed in streamers.yaml.
    streamer_id: int | None = Field(default=None, foreign_key="streamer.id", index=True)
    video_id: str = Field(unique=True, index=True)
    title: str
    duration_s: float | None = None
    status: str = Field(default="queued", index=True)
    error: str | None = None
    audio_path: str | None = None
    wav_path: str | None = None
    chat_path: str | None = None
    heatmap_path: str | None = None
    signals_path: str | None = None
    created_at: datetime = Field(default_factory=utc_now, sa_type=UtcDateTime)


class Candidate(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    stream_id: int = Field(foreign_key="stream.id", index=True)
    # All *_s and peak_t values are seconds from the start of the stream, not the clip file.
    peak_t: float
    start_s: float
    end_s: float
    clip_start_s: float | None = None
    clip_end_s: float | None = None
    signal_scores: dict[str, float] = Field(default_factory=dict, sa_type=JSON)
    total_score: float
    ai_score: int | None = None
    ai_reason: str | None = None
    rejection_reason: str | None = None
    category: str | None = None
    title: str | None = None
    hook: str | None = None
    description: str | None = None
    transcript: str | None = None
    # validate_strings: otherwise a bad status saves fine and only crashes when read back.
    status: CandidateStatus = Field(
        default=CandidateStatus.candidate,
        index=True,
        sa_type=SqlEnum(CandidateStatus, native_enum=False, validate_strings=True),
    )
    raw_clip_path: str | None = None
    words_path: str | None = None
    base_render_path: str | None = None
    render_path: str | None = None
    created_at: datetime = Field(default_factory=utc_now, sa_type=UtcDateTime)


class Upload(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    # Unique so one clip can never be uploaded twice.
    candidate_id: int = Field(foreign_key="candidate.id", unique=True, index=True)
    yt_video_id: str | None = Field(default=None, unique=True, index=True)
    publish_at: datetime = Field(sa_type=UtcDateTime)
    status: str = Field(default="scheduled", index=True)
    quota_units: int = 0
    uploaded_at: datetime | None = Field(default=None, sa_type=UtcDateTime)


class Metric(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    upload_id: int = Field(foreign_key="upload.id", index=True)
    fetched_at: datetime = Field(default_factory=utc_now, sa_type=UtcDateTime)
    views: int
    avg_view_pct: float
    likes: int
    shares: int


def _enable_sqlite_foreign_keys(connection: Any, _record: Any) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine(db_path: Path = DEFAULT_DB_PATH) -> Engine:
    engine = create_engine(URL.create("sqlite", database=str(db_path)))
    event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def init_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = get_engine(db_path)
    try:
        SQLModel.metadata.create_all(engine)
    finally:
        engine.dispose()
    return db_path
