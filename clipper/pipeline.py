import importlib
import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Callable, TypeVar

from sqlmodel import Session, func, select

from clipper import ai_judge, analytics, detector, downloader, transcribe, watcher
from clipper.config import Settings, StreamerConfig
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, utc_now
from clipper.editor import render
from clipper.signals import store as signal_store

logger = logging.getLogger(__name__)

T = TypeVar("T")

LOG_DIR = downloader.DATA_DIR / "logs"
LOG_FILE_NAME = "clipper.log"
LOG_BACKUP_DAYS = 30
LOOP_INTERVAL_S = 15 * 60
HEATMAP_RETRY_WINDOW = timedelta(hours=24)
FAILED_STATUS = "failed"
JUDGED_STATUS = "judged"

STAGES = ("download", "signals", "detect", "cut", "transcribe", "judge", "render")
# Where to pick a stream up again, from the status its last step left behind.
RESUME_STAGE = {
    "queued": "download",
    "downloading_audio": "download",
    "audio_done": "download",
    "downloading_chat": "download",
    "chat_done": "download",
    "fetching_heatmap": "download",
    "heatmap_done": "download",
    "downloading_analysis_video": "download",
    "downloaded": "signals",
    "extracting_signals": "signals",
    "signals_done": "detect",
    "detecting": "detect",
    "detected": "cut",
    "cutting_clips": "cut",
    "clips_ready": "transcribe",
    "transcribing": "transcribe",
    "transcribed": "judge",
    "judging": "judge",
    JUDGED_STATUS: "render",
}
RENDER_ERRORS = (RuntimeError, OSError, ValueError, subprocess.CalledProcessError)
# Raw clips of these are still needed to judge, render or review them.
CLIP_STATUSES_IN_WORK = (CandidateStatus.candidate, CandidateStatus.ai_passed, CandidateStatus.rendered)
STREAM_AUDIO_FILES = ("audio.m4a", "audio.wav", "analysis.mp4")


@dataclass
class CleanupReport:
    files: list[Path] = field(default_factory=list)
    total_bytes: int = 0
    deleted: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass
class StreamProgress:
    rendered: int = 0
    waiting_for_chat_judging: int = 0


@dataclass
class CycleSummary:
    live_uploads: bool = False
    new_streams: int = 0
    heatmap_candidates: int = 0
    streams_advanced: int = 0
    streams_not_approved: int = 0
    clips_rendered: int = 0
    waiting_for_chat_judging: int = 0
    waiting_for_review: int = 0
    uploads_scheduled: int = 0
    uploads_sent: int = 0
    metrics_fetched: int = 0
    failed_streams: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    cleanup: CleanupReport | None = None
    duration_s: float = 0.0


def configure_cycle_logging(log_dir: Path | None = None) -> Path:
    """Send log lines to data/logs/clipper.log, starting a new file each midnight."""
    directory = log_dir or LOG_DIR
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / LOG_FILE_NAME
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, TimedRotatingFileHandler) and Path(handler.baseFilename) == log_path.resolve():
            return log_path
    handler = TimedRotatingFileHandler(
        log_path, when="midnight", backupCount=LOG_BACKUP_DAYS, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root.addHandler(handler)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    return log_path


def _phase8_module(name: str) -> Any:
    # Imported on use so the cycle still runs when the uploader is not built yet.
    return importlib.import_module(f"clipper.{name}")


def _set_stream_status(session: Session, stream: Stream, status: str, error: str | None = None) -> None:
    stream.status = status
    stream.error = error
    session.add(stream)
    session.commit()
    session.refresh(stream)


def is_approved(session: Session, stream: Stream) -> bool:
    if stream.streamer_id is None:
        return False
    streamer = session.get(Streamer, stream.streamer_id)
    return bool(streamer and streamer.allows_clipping)


def resume_stage(stream: Stream) -> str | None:
    return RESUME_STAGE.get(stream.status)


def _load_signals(stream: Stream, session: Session, settings: Settings) -> dict[str, Any]:
    """Read saved signals without moving the stream's status backwards."""
    if not stream.wav_path or not Path(stream.wav_path).is_file():
        return {}
    previous = stream.status
    signals = signal_store.extract_signals(stream, session, settings)
    if stream.status != previous:
        _set_stream_status(session, stream, previous)
    return signals


def judge_stream(
    stream: Stream, session: Session, settings: Settings, signals: Callable[[], dict[str, Any]]
) -> int:
    """Judge waiting clips. Returns how many clips wait for judging in Claude Code chat."""
    if ai_judge.has_credentials():
        if ai_judge.pending_candidates(stream, session):
            ai_judge.judge_candidates(stream, session, settings, signals())
        else:
            _set_stream_status(session, stream, JUDGED_STATUS)
        return 0
    _report, problems = ai_judge.import_chat_verdicts(stream, session, settings)
    for problem in problems:
        logger.warning("%s chat verdict problem: %s", stream.video_id, problem)
    pending = ai_judge.pending_candidates(stream, session)
    if not pending:
        _set_stream_status(session, stream, JUDGED_STATUS)
        return 0
    not_exported = [
        candidate
        for candidate in pending
        if not (ai_judge.queue_directory(stream, candidate) / ai_judge.SHEET_FILE_NAME).is_file()
    ]
    if not_exported:
        ai_judge.export_for_chat_judging(stream, session, settings, signals())
        logger.info(
            "%s: %d clips ready for judging in Claude Code, then run: python -m clipper judge-import %s",
            stream.video_id, len(pending), stream.video_id,
        )
    return len(pending)


def render_passed_clips(stream: Stream, session: Session) -> int:
    """Render clips that passed the judge and have no final video yet."""
    rendered = 0
    for candidate in detector.stream_candidates(stream, session):
        if candidate.status is not CandidateStatus.ai_passed:
            continue
        try:
            render.render_final(candidate, stream, session)
            rendered += 1
        except RENDER_ERRORS as error:
            logger.warning("Could not render clip %s: %s", candidate.id, error)
    return rendered


def advance_stream(stream: Stream, session: Session, settings: Settings) -> StreamProgress:
    """Run every step this stream has not finished yet, starting where it stopped."""
    stage = resume_stage(stream)
    if stage is None:
        logger.warning("%s has unknown status %r; skipping", stream.video_id, stream.status)
        return StreamProgress()
    start = STAGES.index(stage)
    loaded: dict[str, dict[str, Any]] = {}

    def signals() -> dict[str, Any]:
        if "signals" not in loaded:
            loaded["signals"] = _load_signals(stream, session, settings)
        return loaded["signals"]

    if start <= STAGES.index("download"):
        downloader.process_stream(session, downloader.video_url(stream.video_id))
    if start <= STAGES.index("signals"):
        loaded["signals"] = signal_store.extract_signals(stream, session, settings)
    if start <= STAGES.index("detect"):
        detector.detect_candidates(stream, session, settings, signals())
    if start <= STAGES.index("cut"):
        detector.cut_candidate_clips(stream, session)
    if start <= STAGES.index("transcribe"):
        transcribe.transcribe_candidates(stream, session, settings)
    progress = StreamProgress()
    if start <= STAGES.index("judge"):
        progress.waiting_for_chat_judging = judge_stream(stream, session, settings, signals)
    progress.rendered = render_passed_clips(stream, session)
    return progress


def _mark_failed(session: Session, stream: Stream, error: Exception) -> None:
    session.rollback()
    session.refresh(stream)
    if stream.status != FAILED_STATUS:
        _set_stream_status(session, stream, FAILED_STATUS, error=str(error))


def advance_streams(session: Session, settings: Settings, summary: CycleSummary) -> None:
    for stream in session.exec(select(Stream).order_by(Stream.id)).all():
        if stream.status == FAILED_STATUS:
            summary.failed_streams.append(stream.video_id)
            continue
        if not is_approved(session, stream):
            # Hand-added streams are left to the manual commands; only approved streamers run unattended.
            if stream.status != JUDGED_STATUS:
                summary.streams_not_approved += 1
            continue
        try:
            progress = advance_stream(stream, session, settings)
        except Exception as error:
            # One broken stream must not stop the others.
            logger.exception("Stream %s failed", stream.video_id)
            _mark_failed(session, stream, error)
            summary.failed_streams.append(stream.video_id)
            continue
        summary.streams_advanced += 1
        summary.clips_rendered += progress.rendered
        summary.waiting_for_chat_judging += progress.waiting_for_chat_judging


def _past_detection(stream: Stream) -> bool:
    stage = resume_stage(stream)
    return stage is not None and STAGES.index(stage) >= STAGES.index("cut")


def refetch_missing_heatmaps(session: Session, settings: Settings, now: datetime) -> int:
    """Ask again for most-replayed data on recent streams. Returns how many new moments were added."""
    added = 0
    recent = select(Stream).where(
        Stream.heatmap_path.is_(None), Stream.created_at >= now - HEATMAP_RETRY_WINDOW
    )
    for stream in session.exec(recent).all():
        if not is_approved(session, stream) or not _past_detection(stream):
            continue
        if not stream.wav_path or not Path(stream.wav_path).is_file():
            continue
        try:
            added += _rescore_with_heatmap(stream, session, settings)
        except Exception as error:
            # A failed re-score marks only this stream as failed (inside the step itself).
            logger.warning("Could not re-check most-replayed data for %s: %s", stream.video_id, error)
    return added


def _rescore_with_heatmap(stream: Stream, session: Session, settings: Settings) -> int:
    if not downloader.refetch_heatmap(stream, session):
        return 0
    previous = stream.status
    before = len(detector.stream_candidates(stream, session))
    signals = signal_store.extract_signals(stream, session, settings)
    new_count = len(detector.detect_candidates(stream, session, settings, signals)) - before
    logger.info("%s: most-replayed data arrived, %d new moments", stream.video_id, new_count)
    if new_count == 0:
        _set_stream_status(session, stream, previous)
    # Otherwise the stream stays "detected", so this cycle cuts, judges and renders only the new ones.
    return new_count


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _cleanable_stream_files(stream: Stream) -> list[Path]:
    directory = downloader.vod_directory(stream.video_id)
    files = [directory / name for name in STREAM_AUDIO_FILES]
    if directory.is_dir():
        files += sorted(directory.glob("*.part"))
    return [path for path in files if path.is_file()]


def _cleanable_clip_files(stream: Stream, session: Session) -> list[Path]:
    files = []
    for candidate in detector.stream_candidates(stream, session):
        if candidate.status in CLIP_STATUSES_IN_WORK or not candidate.raw_clip_path:
            continue
        path = Path(candidate.raw_clip_path)
        if path.is_file():
            files.append(path)
    return files


def cleanup_old_files(session: Session, settings: Settings, now: datetime) -> CleanupReport:
    """Find raw audio, analysis videos and raw clips of old streams.

    Only reports them unless settings.cleanup_confirmed is true. Final renders and
    database rows are never touched.
    """
    cleanup = CleanupReport()
    cutoff = now - timedelta(days=settings.keep_days)
    old_streams = session.exec(select(Stream).where(Stream.created_at < cutoff)).all()
    for stream in old_streams:
        stage = resume_stage(stream)
        # Streams still downloading or failed may need their audio again.
        if stage is None or STAGES.index(stage) < STAGES.index("transcribe"):
            continue
        cleanup.files += _cleanable_stream_files(stream) + _cleanable_clip_files(stream, session)
    cleanup.total_bytes = sum(_file_size(path) for path in cleanup.files)
    if not settings.cleanup_confirmed:
        return cleanup
    for path in cleanup.files:
        try:
            path.unlink()
        except OSError as error:
            cleanup.errors.append(f"{path}: {error}")
    cleanup.deleted = True
    return cleanup


def count_waiting_for_review(session: Session) -> int:
    query = select(func.count()).select_from(Candidate).where(Candidate.status == CandidateStatus.rendered)
    return session.exec(query).one()


def _run_stage(
    session: Session, summary: CycleSummary, name: str, action: Callable[[], T], default: T
) -> T:
    try:
        return action()
    except Exception as error:
        # A broken stage is reported, and the rest of the cycle still runs.
        session.rollback()
        logger.exception("Cycle stage %r failed", name)
        summary.problems.append(f"{name}: {error}")
        return default


def run_cycle(
    session: Session,
    settings: Settings,
    streamers: list[StreamerConfig],
    live: bool = False,
    now: datetime | None = None,
) -> CycleSummary:
    """One hands-free pass: find, process, render, schedule, upload, measure, tidy up."""
    started = time.perf_counter()
    current_time = now or utc_now()
    summary = CycleSummary(live_uploads=live and settings.auto_upload)
    if live and not settings.auto_upload:
        summary.problems.append("--live ignored: auto_upload is false in settings.yaml, uploads stay dry-run")

    summary.new_streams = _run_stage(
        session, summary, "watch", lambda: len(watcher.watch_once(session, settings, streamers)), 0
    )
    summary.heatmap_candidates = _run_stage(
        session, summary, "heatmap re-check",
        lambda: refetch_missing_heatmaps(session, settings, current_time), 0,
    )
    _run_stage(session, summary, "streams", lambda: advance_streams(session, settings, summary), None)
    summary.uploads_scheduled = _run_stage(
        session, summary, "schedule",
        lambda: len(_phase8_module("scheduler").assign_slots(session, settings)), 0,
    )
    summary.uploads_sent = _run_stage(
        session, summary, "upload",
        lambda: len(_phase8_module("scheduler").upload_due(session, settings, live=summary.live_uploads)), 0,
    )
    summary.metrics_fetched = _run_stage(
        session, summary, "metrics",
        lambda: analytics.fetch_metrics(session, settings, now=current_time), 0,
    )
    summary.cleanup = _run_stage(
        session, summary, "cleanup", lambda: cleanup_old_files(session, settings, current_time), None
    )
    summary.waiting_for_review = _run_stage(
        session, summary, "review count", lambda: count_waiting_for_review(session), 0
    )
    summary.duration_s = time.perf_counter() - started
    # Also in the log file, because scheduled runs have nobody watching the console.
    logger.info(
        "Cycle finished in %.1f s: %d new streams, %d clips rendered, %d waiting for review, "
        "%d uploads scheduled, %d failed streams, problems: %s",
        summary.duration_s, summary.new_streams, summary.clips_rendered, summary.waiting_for_review,
        summary.uploads_scheduled, len(summary.failed_streams), summary.problems or "none",
    )
    return summary


def _format_cleanup(cleanup: CleanupReport | None, keep_days: int) -> list[str]:
    if cleanup is None or not cleanup.files:
        return [f"Cleanup: nothing older than {keep_days} days to remove"]
    size_gb = cleanup.total_bytes / 1_000_000_000
    if cleanup.deleted:
        lines = [f"Cleanup: deleted {len(cleanup.files) - len(cleanup.errors)} files ({size_gb:.1f} GB)"]
        return lines + [f"  could not delete {error}" for error in cleanup.errors]
    lines = [
        f"Cleanup (report only): {len(cleanup.files)} files, {size_gb:.1f} GB could be deleted. "
        "Set cleanup_confirmed: true in settings.yaml to allow it."
    ]
    return lines + [f"  {path}" for path in cleanup.files]


def format_summary(summary: CycleSummary, keep_days: int) -> str:
    upload_mode = "live" if summary.live_uploads else "dry-run"
    lines = [
        f"New streams: {summary.new_streams}",
        f"Streams worked on: {summary.streams_advanced}",
        f"New moments from most-replayed data: {summary.heatmap_candidates}",
        f"Clips rendered: {summary.clips_rendered}",
        f"Clips waiting for Claude Code judging: {summary.waiting_for_chat_judging}",
        f"Clips waiting for review: {summary.waiting_for_review}",
        f"Uploads scheduled: {summary.uploads_scheduled}",
        f"Uploads sent ({upload_mode}): {summary.uploads_sent}",
        f"Metrics fetched: {summary.metrics_fetched}",
    ]
    if summary.streams_not_approved:
        lines.append(
            f"Streams left for manual commands (streamer not approved for clipping): {summary.streams_not_approved}"
        )
    if summary.failed_streams:
        lines.append(
            f"Failed streams (fix, then run `python -m clipper process <url>`): {', '.join(summary.failed_streams)}"
        )
    lines += _format_cleanup(summary.cleanup, keep_days)
    lines += [f"Problem: {problem}" for problem in summary.problems]
    lines.append(f"Cycle took {summary.duration_s:.1f} s")
    return "\n".join(lines)
