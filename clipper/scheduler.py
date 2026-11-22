"""Gives approved clips publish times and uploads the ones due in the next 24 hours."""

import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlmodel import Session, select

from clipper import postiz, uploader
from clipper.config import Settings, StreamerConfig, UploadSettings, load_streamers
from clipper.db import Candidate, CandidateStatus, Stream, Upload, utc_now

logger = logging.getLogger(__name__)

UPLOAD_WINDOW = timedelta(hours=24)
# publishAt must still be in the future when YouTube finishes processing the upload.
MIN_LEAD = timedelta(minutes=15)
MAX_DAYS_AHEAD = 366


def daily_cap(upload_settings: UploadSettings) -> int:
    quota_cap = upload_settings.daily_upload_limit // upload_settings.quota_units_per_upload
    return min(upload_settings.max_uploads_per_day, len(upload_settings.slots), quota_cap)


def slot_times(upload_settings: UploadSettings, first_day: date, days: int) -> Iterator[datetime]:
    """Every slot from first_day on, as UTC times, in order."""
    zone = ZoneInfo(upload_settings.timezone)
    for offset in range(days):
        day = first_day + timedelta(days=offset)
        for slot in sorted(upload_settings.slots):
            hour, minute = (int(part) for part in slot.split(":"))
            yield datetime.combine(day, time(hour, minute), tzinfo=zone).astimezone(timezone.utc)


def _approved_by_score(session: Session) -> list[Candidate]:
    already_planned = set(session.exec(select(Upload.candidate_id)).all())
    approved = session.exec(
        select(Candidate)
        .where(Candidate.status == CandidateStatus.approved)
        .order_by(Candidate.ai_score.desc().nulls_last(), Candidate.id)
    ).all()
    return [candidate for candidate in approved if candidate.id not in already_planned]


def _allowed_with_streamer(
    session: Session, candidates: list[Candidate], streamers: list[StreamerConfig],
) -> list[tuple[Candidate, int]]:
    allowed = []
    for candidate in candidates:
        try:
            _, streamer = uploader.check_upload_allowed(session, candidate, streamers)
        except uploader.PermissionRefusedError as error:
            logger.warning("%s", error)
            continue
        if not candidate.render_path:
            logger.warning("Clip %s skipped: it has no rendered video.", candidate.id)
            continue
        allowed.append((candidate, streamer.id))
    return allowed


def _existing_slots(session: Session) -> dict[datetime, int | None]:
    rows = session.exec(
        select(Upload.publish_at, Stream.streamer_id)
        .join(Candidate, Candidate.id == Upload.candidate_id)
        .join(Stream, Stream.id == Candidate.stream_id)
    ).all()
    return {publish_at: streamer_id for publish_at, streamer_id in rows}


def assign_slots(
    session: Session,
    settings: Settings,
    now: datetime | None = None,
    streamers: Iterable[StreamerConfig] | None = None,
) -> list[Upload]:
    """Schedule approved clips, best AI score first, into the next free slots."""
    now = now or utc_now()
    configs = load_streamers() if streamers is None else list(streamers)
    waiting = _allowed_with_streamer(session, _approved_by_score(session), configs)
    if not waiting:
        return []

    zone = ZoneInfo(settings.upload.timezone)
    occupied = _existing_slots(session)
    per_day = Counter(moment.astimezone(zone).date() for moment in occupied)
    cap = daily_cap(settings.upload)
    # Starts yesterday so the first free slot knows who posted just before it.
    grid = list(slot_times(settings.upload, now.astimezone(zone).date() - timedelta(days=1), MAX_DAYS_AHEAD))
    scheduled = []
    for index, slot in enumerate(grid):
        if not waiting:
            break
        day = slot.astimezone(zone).date()
        if slot <= now + MIN_LEAD or slot in occupied or per_day[day] >= cap:
            continue
        neighbours = {occupied.get(grid[index - 1]) if index else None}
        if index + 1 < len(grid):
            neighbours.add(occupied.get(grid[index + 1]))
        choice = next((item for item in waiting if item[1] not in neighbours), None)
        if choice is None:
            continue
        waiting.remove(choice)
        candidate, streamer_id = choice
        upload_row = Upload(candidate_id=candidate.id, publish_at=slot, status="scheduled")
        candidate.status = CandidateStatus.scheduled
        session.add(upload_row)
        session.add(candidate)
        occupied[slot] = streamer_id
        per_day[day] += 1
        scheduled.append(upload_row)
    session.commit()
    for upload_row in scheduled:
        session.refresh(upload_row)
    return scheduled


def _release_missed(session: Session, upload_row: Upload, candidate: Candidate) -> None:
    logger.warning(
        "Clip %s missed its publish time %s; it is approved again. Run schedule to give it a new slot.",
        candidate.id, upload_row.publish_at,
    )
    candidate.status = CandidateStatus.approved
    session.add(candidate)
    session.delete(upload_row)
    session.commit()


def _cross_post(settings: Settings, candidate: Candidate, plan: uploader.UploadPlan, publish_at: datetime, live: bool) -> None:
    if not settings.postiz.enabled:
        return
    snippet = plan.request_body["snippet"]
    try:
        postiz.schedule_post(
            settings.postiz, plan.video_path, snippet["description"], snippet["title"], publish_at, live=live,
        )
    except (postiz.PostizError, OSError) as error:
        logger.warning("Cross-posting clip %s through Postiz failed: %s", candidate.id, error)


class ConnectionSetupError(RuntimeError):
    """Signing in to YouTube failed, so no clip can be uploaded this run."""


def _connect() -> Any:
    try:
        return uploader.build_client(uploader.get_credentials())
    except uploader.UploaderError as error:
        raise ConnectionSetupError(str(error)) from error


def _record_upload(
    session: Session, settings: Settings, upload_row: Upload, candidate: Candidate, video_id: str, now: datetime,
) -> None:
    upload_row.yt_video_id = video_id
    upload_row.status = "published"
    upload_row.quota_units = settings.upload.quota_units_per_upload
    upload_row.uploaded_at = now
    candidate.status = CandidateStatus.published
    session.add(upload_row)
    session.add(candidate)
    session.commit()
    session.refresh(upload_row)


def upload_due(
    session: Session,
    settings: Settings,
    live: bool,
    now: datetime | None = None,
    client: Any = None,
    streamers: Iterable[StreamerConfig] | None = None,
) -> list[Upload]:
    """Upload scheduled clips publishing within 24 hours. Without live, nothing is sent or saved."""
    now = now or utc_now()
    configs = load_streamers() if streamers is None else list(streamers)
    due = session.exec(
        select(Upload)
        .where(Upload.status == "scheduled", Upload.publish_at <= now + UPLOAD_WINDOW)
        .order_by(Upload.publish_at)
    ).all()
    handled: list[Upload] = []
    for upload_row in due:
        candidate = session.get(Candidate, upload_row.candidate_id)
        if upload_row.publish_at <= now + MIN_LEAD:
            if live:
                _release_missed(session, upload_row, candidate)
            else:
                logger.warning("Clip %s missed its publish time %s.", candidate.id, upload_row.publish_at)
            continue
        try:
            uploader.check_upload_allowed(session, candidate, configs)
            planned_units = 0 if live else len(handled) * settings.upload.quota_units_per_upload
            uploader.check_quota(session, settings, now, pending_units=planned_units)
            if live and client is None:
                # Missing OAuth setup stops the whole run instead of repeating for every clip.
                client = _connect()
            plan = uploader.upload(session, candidate, upload_row.publish_at, live=live, client=client, streamers=configs)
        except uploader.QuotaExceededError as error:
            logger.warning("%s", error)
            break
        except uploader.UploaderError as error:
            logger.warning("%s", error)
            continue
        if live:
            _record_upload(session, settings, upload_row, candidate, plan.video_id, now)
        _cross_post(settings, candidate, plan, upload_row.publish_at, live)
        handled.append(upload_row)
    return handled
