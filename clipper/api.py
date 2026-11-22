import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.engine import Engine
from sqlmodel import Session, func, select

from clipper import db
from clipper.ai_judge import MAX_HOOK_WORDS
from clipper.config import ClipLength, load_settings
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, Upload
from clipper.editor import render

logger = logging.getLogger(__name__)

DASHBOARD_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
# YouTube's own limits; it also refuses angle brackets in titles and descriptions.
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000
MAX_TRIM_STEP_S = 10.0
DECIDABLE_STATUSES = (CandidateStatus.rendered, CandidateStatus.approved, CandidateStatus.rejected)
RERENDERABLE_STATUSES = (CandidateStatus.rendered, CandidateStatus.approved)


@dataclass
class RenderJobs:
    """Re-renders run one at a time; the database has no status for 'rendering'."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    active: set[int] = field(default_factory=set)
    errors: dict[int, str] = field(default_factory=dict)


class ClipEdit(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=MAX_TITLE_CHARS)
    hook: str | None = Field(default=None, min_length=1)
    description: str | None = Field(default=None, max_length=MAX_DESCRIPTION_CHARS)

    @field_validator("title", "hook", "description")
    @classmethod
    def strip_and_check_brackets(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "<" in value or ">" in value:
            raise ValueError("YouTube does not allow < or > characters")
        return value.strip()

    @field_validator("title", "hook")
    @classmethod
    def check_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("hook")
    @classmethod
    def check_hook_words(cls, value: str | None) -> str | None:
        if value is not None and len(value.split()) > MAX_HOOK_WORDS:
            raise ValueError(f"hook must be at most {MAX_HOOK_WORDS} words")
        return value


class Retrim(BaseModel):
    start_delta: float = Field(default=0.0, ge=-MAX_TRIM_STEP_S, le=MAX_TRIM_STEP_S)
    end_delta: float = Field(default=0.0, ge=-MAX_TRIM_STEP_S, le=MAX_TRIM_STEP_S)


router = APIRouter()


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as session:
        yield session


def _jobs(request: Request) -> RenderJobs:
    return request.app.state.render_jobs


def _video_url(candidate: Candidate) -> str | None:
    if not candidate.render_path or not Path(candidate.render_path).is_file():
        return None
    # The version stops the browser showing a cached copy after a re-render.
    version = int(Path(candidate.render_path).stat().st_mtime)
    return f"/media/{candidate.id}?v={version}"


def _clip_view(candidate: Candidate, session: Session, jobs: RenderJobs) -> dict[str, Any]:
    stream = session.get(Stream, candidate.stream_id)
    streamer = session.get(Streamer, stream.streamer_id) if stream and stream.streamer_id else None
    return {
        "id": candidate.id,
        "status": candidate.status.value,
        "streamer": streamer.name if streamer else None,
        "stream_title": stream.title if stream else None,
        "stream_video_id": stream.video_id if stream else None,
        "ai_score": candidate.ai_score,
        "category": candidate.category,
        "hook": candidate.hook,
        "title": candidate.title,
        "description": candidate.description,
        "transcript": candidate.transcript,
        "start_s": candidate.start_s,
        "end_s": candidate.end_s,
        "length_s": round(candidate.end_s - candidate.start_s, 3),
        "clip_start_s": candidate.clip_start_s,
        "clip_end_s": candidate.clip_end_s,
        "video_url": _video_url(candidate),
        "rendering": candidate.id in jobs.active,
        "render_error": jobs.errors.get(candidate.id),
    }


def _get_candidate(session: Session, candidate_id: int) -> Candidate:
    candidate = session.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail=f"Unknown clip {candidate_id}")
    return candidate


def _ensure_not_rendering(candidate_id: int, jobs: RenderJobs) -> None:
    if candidate_id in jobs.active:
        raise HTTPException(status_code=409, detail=f"Clip {candidate_id} is being re-rendered")


def _rerender(engine: Engine, jobs: RenderJobs, candidate_id: int, start_s: float, end_s: float) -> None:
    with jobs.lock, Session(engine) as session:
        candidate = session.get(Candidate, candidate_id)
        old_range = (candidate.start_s, candidate.end_s)
        shift_s = start_s - old_range[0]
        original_judgement = render.load_judgement(candidate) if candidate.raw_clip_path else {}
        try:
            candidate.start_s, candidate.end_s = start_s, end_s
            if candidate.raw_clip_path:
                render.apply_start_shift(candidate, shift_s)
            render.render_final(candidate, session.get(Stream, candidate.stream_id), session)
            candidate.status = CandidateStatus.rendered
            session.add(candidate)
            session.commit()
        except Exception as error:  # Any failure must reach the dashboard, not vanish in the worker thread.
            logger.exception("Re-render of clip %s failed", candidate_id)
            session.rollback()
            candidate = session.get(Candidate, candidate_id)
            candidate.start_s, candidate.end_s = old_range
            if original_judgement:
                judgement_path = Path(candidate.raw_clip_path).with_suffix(".judgement.json")
                judgement_path.write_text(
                    json.dumps(original_judgement, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            session.add(candidate)
            session.commit()
            jobs.errors[candidate_id] = str(error) or type(error).__name__
        finally:
            jobs.active.discard(candidate_id)


def _queue_rerender(
    request: Request, background: BackgroundTasks, candidate: Candidate, start_s: float, end_s: float
) -> None:
    jobs = _jobs(request)
    jobs.active.add(candidate.id)
    jobs.errors.pop(candidate.id, None)
    background.add_task(_rerender, request.app.state.engine, jobs, candidate.id, start_s, end_s)


def retrimmed_range(candidate: Candidate, start_delta: float, end_delta: float, length: ClipLength) -> tuple[float, float]:
    """Move the clip edges, kept inside the downloaded clip and the allowed Short length."""
    lower = candidate.clip_start_s if candidate.clip_start_s is not None else candidate.start_s
    upper = candidate.clip_end_s if candidate.clip_end_s is not None else candidate.end_s
    start_s = round(min(max(candidate.start_s + start_delta, lower), upper), 3)
    end_s = round(max(min(candidate.end_s + end_delta, upper), lower), 3)
    if (start_s, end_s) == (candidate.start_s, candidate.end_s):
        raise ValueError("The clip is already at the edge of the downloaded footage")
    if not length.min_s <= end_s - start_s <= length.max_s:
        raise ValueError(
            f"The clip would be {end_s - start_s:.1f} s long; it must be {length.min_s:g}-{length.max_s:g} s"
        )
    return start_s, end_s


@router.get("/clips")
def list_clips(
    request: Request, status: CandidateStatus | None = None, session: Session = Depends(get_session)
) -> list[dict[str, Any]]:
    query = select(Candidate)
    if status is not None:
        query = query.where(Candidate.status == status)
    candidates = session.exec(query.order_by(Candidate.ai_score.desc(), Candidate.id)).all()
    return [_clip_view(candidate, session, _jobs(request)) for candidate in candidates]


@router.get("/clips/{candidate_id}")
def get_clip(candidate_id: int, request: Request, session: Session = Depends(get_session)) -> dict[str, Any]:
    return _clip_view(_get_candidate(session, candidate_id), session, _jobs(request))


def _decide(request: Request, session: Session, candidate_id: int, status: CandidateStatus) -> dict[str, Any]:
    candidate = _get_candidate(session, candidate_id)
    _ensure_not_rendering(candidate_id, _jobs(request))
    if candidate.status not in DECIDABLE_STATUSES or not candidate.render_path:
        raise HTTPException(status_code=409, detail=f"Clip {candidate_id} is {candidate.status.value}")
    candidate.status = status
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    return _clip_view(candidate, session, _jobs(request))


@router.post("/clips/{candidate_id}/approve")
def approve_clip(candidate_id: int, request: Request, session: Session = Depends(get_session)) -> dict[str, Any]:
    return _decide(request, session, candidate_id, CandidateStatus.approved)


@router.post("/clips/{candidate_id}/reject")
def reject_clip(candidate_id: int, request: Request, session: Session = Depends(get_session)) -> dict[str, Any]:
    return _decide(request, session, candidate_id, CandidateStatus.rejected)


@router.patch("/clips/{candidate_id}")
def edit_clip(
    candidate_id: int, edit: ClipEdit, request: Request, background: BackgroundTasks,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    candidate = _get_candidate(session, candidate_id)
    _ensure_not_rendering(candidate_id, _jobs(request))
    hook_changed = edit.hook is not None and edit.hook != candidate.hook
    for name, value in edit.model_dump(exclude_none=True).items():
        setattr(candidate, name, value)
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    # The hook is burned into the video, so the Short must be rendered again to show it.
    if hook_changed and candidate.status in RERENDERABLE_STATUSES:
        _queue_rerender(request, background, candidate, candidate.start_s, candidate.end_s)
    return _clip_view(candidate, session, _jobs(request))


@router.post("/clips/{candidate_id}/retrim", status_code=202)
def retrim_clip(
    candidate_id: int, retrim: Retrim, request: Request, background: BackgroundTasks,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    candidate = _get_candidate(session, candidate_id)
    _ensure_not_rendering(candidate_id, _jobs(request))
    if candidate.status not in RERENDERABLE_STATUSES:
        raise HTTPException(status_code=409, detail=f"Clip {candidate_id} is {candidate.status.value}")
    try:
        start_s, end_s = retrimmed_range(
            candidate, retrim.start_delta, retrim.end_delta, request.app.state.clip_length
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    _queue_rerender(request, background, candidate, start_s, end_s)
    return _clip_view(candidate, session, _jobs(request))


@router.get("/media/{candidate_id}")
def get_media(candidate_id: int, session: Session = Depends(get_session)) -> FileResponse:
    candidate = _get_candidate(session, candidate_id)
    if not candidate.render_path or not Path(candidate.render_path).is_file():
        raise HTTPException(status_code=404, detail=f"Clip {candidate_id} has no rendered video")
    # FileResponse answers Range requests with 206, which video seeking needs.
    return FileResponse(candidate.render_path, media_type="video/mp4")


@router.get("/schedule")
def get_schedule(session: Session = Depends(get_session)) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    rows = session.exec(
        select(Upload, Candidate)
        .join(Candidate, Upload.candidate_id == Candidate.id)
        .where(Upload.publish_at >= now)
        .order_by(Upload.publish_at)
    ).all()
    return [
        {
            "upload_id": upload.id,
            "candidate_id": candidate.id,
            "title": candidate.title,
            "hook": candidate.hook,
            "publish_at": upload.publish_at.isoformat(),
            "status": upload.status,
            "yt_video_id": upload.yt_video_id,
        }
        for upload, candidate in rows
    ]


@router.get("/stats")
def get_stats(session: Session = Depends(get_session)) -> dict[str, int]:
    counts = {status.value: 0 for status in CandidateStatus}
    rows = session.exec(select(Candidate.status, func.count()).group_by(Candidate.status)).all()
    for status, count in rows:
        counts[CandidateStatus(status).value] = count
    return counts


def create_app(db_path: Path = db.DEFAULT_DB_PATH, clip_length: ClipLength | None = None) -> FastAPI:
    app = FastAPI(title="Clipper review API")
    app.state.engine = db.get_engine(db.init_db(db_path))
    app.state.clip_length = clip_length or load_settings().clip_length
    app.state.render_jobs = RenderJobs()
    app.add_middleware(
        CORSMiddleware, allow_origins=list(DASHBOARD_ORIGINS), allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router)
    return app
