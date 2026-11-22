import importlib
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata
from sqlmodel import Session, select

from clipper.config import SETTINGS_PATH, ConfigError, Settings, SignalWeights, load_settings
from clipper.db import Candidate, Metric, Stream, Streamer, Upload, utc_now
from clipper.downloader import DATA_DIR

logger = logging.getLogger(__name__)

SIGNAL_NAMES = tuple(SignalWeights.model_fields)
METRIC_NAMES = ("views", "averageViewPercentage", "likes", "shares")
METRICS_MIN_AGE = timedelta(hours=48)
METRICS_FRESH_FOR = timedelta(hours=24)
MIN_CLIPS_FOR_WEIGHTS = 30
CURRENT_WEIGHT_SHARE = 0.7
WEIGHT_DECIMALS = 4
MIN_CORRELATION_SAMPLES = 3
DEFAULT_TOKEN_PATH = DATA_DIR / "secrets" / "token.json"
UNKNOWN_GROUP = "unknown"
WEIGHT_LINE = re.compile(r"^(?P<indent>\s+)(?P<name>\w+):(?P<space>\s*)(?P<value>[-+0-9.eE]+)(?P<rest>.*)$")


class AnalyticsError(Exception):
    """Metrics could not be fetched or new weights could not be written."""


@dataclass
class ClipPerformance:
    upload_id: int
    streamer: str
    category: str
    signal_scores: dict[str, float]
    views: int
    avg_view_pct: float
    likes: int
    shares: int


@dataclass
class GroupStats:
    name: str
    clips: int
    mean_views: float
    median_views: float
    mean_view_pct: float
    likes: int
    shares: int


@dataclass
class AnalyticsReport:
    clip_count: int
    by_category: list[GroupStats]
    by_streamer: list[GroupStats]
    correlations: dict[str, float | None]


@dataclass
class WeightSuggestion:
    clip_count: int
    current: dict[str, float]
    fitted: dict[str, float] | None = None
    proposed: dict[str, float] | None = None
    applied: bool = False
    backup_path: Path | None = None
    notes: list[str] = field(default_factory=list)


# ---------- fetching ----------

def uploads_needing_metrics(session: Session, now: datetime) -> list[Upload]:
    query = select(Upload).where(
        Upload.yt_video_id.is_not(None), Upload.publish_at <= now - METRICS_MIN_AGE
    )
    fresh_after = now - METRICS_FRESH_FOR
    fresh_ids = set(
        session.exec(select(Metric.upload_id).where(Metric.fetched_at >= fresh_after)).all()
    )
    return [upload for upload in session.exec(query).all() if upload.id not in fresh_ids]


def _token_path(uploader: Any) -> Path:
    return Path(getattr(uploader, "TOKEN_PATH", DEFAULT_TOKEN_PATH))


def build_analytics_service() -> Any:
    try:
        uploader = importlib.import_module("clipper.uploader")
    except ImportError as error:
        raise AnalyticsError("The YouTube uploader is not installed yet, so metrics cannot be fetched.") from error
    token_path = _token_path(uploader)
    if not token_path.is_file():
        # Without a saved token the login flow would open a browser and block an unattended run.
        raise AnalyticsError(
            f"No Google login saved yet ({token_path}). Sign in once through the uploader, "
            "then metrics can be fetched."
        )
    from googleapiclient.discovery import build

    return build("youtubeAnalytics", "v2", credentials=uploader.get_credentials(), cache_discovery=False)


def parse_metrics_response(response: dict[str, Any]) -> dict[str, float]:
    headers = [column["name"] for column in response.get("columnHeaders", [])]
    rows = response.get("rows") or []
    values = dict(zip(headers, rows[0])) if rows else {}
    return {name: float(values.get(name) or 0) for name in METRIC_NAMES}


def query_video_metrics(service: Any, video_id: str, start: datetime, end: datetime) -> dict[str, float]:
    response = service.reports().query(
        ids="channel==MINE",
        startDate=start.date().isoformat(),
        endDate=end.date().isoformat(),
        metrics=",".join(METRIC_NAMES),
        filters=f"video=={video_id}",
    ).execute()
    return parse_metrics_response(response)


def fetch_metrics(
    session: Session, settings: Settings, now: datetime | None = None, service: Any = None
) -> int:
    """Store fresh view counts for uploads older than 48 hours. Returns how many were stored."""
    current_time = now or utc_now()
    due = uploads_needing_metrics(session, current_time)
    if not due:
        return 0
    active_service = service if service is not None else build_analytics_service()
    stored = 0
    for upload in due:
        try:
            values = query_video_metrics(active_service, upload.yt_video_id, upload.publish_at, current_time)
        except Exception as error:
            # One video's API error should not lose the numbers for the others.
            logger.warning("Could not fetch metrics for %s: %s", upload.yt_video_id, error)
            continue
        session.add(
            Metric(
                upload_id=upload.id,
                fetched_at=current_time,
                views=int(values["views"]),
                avg_view_pct=values["averageViewPercentage"],
                likes=int(values["likes"]),
                shares=int(values["shares"]),
            )
        )
        session.commit()
        stored += 1
    return stored


# ---------- reporting ----------

def latest_performance(session: Session) -> list[ClipPerformance]:
    latest: dict[int, Metric] = {}
    for metric in session.exec(select(Metric).order_by(Metric.fetched_at)).all():
        latest[metric.upload_id] = metric
    clips = []
    for upload_id, metric in latest.items():
        upload = session.get(Upload, upload_id)
        candidate = session.get(Candidate, upload.candidate_id)
        stream = session.get(Stream, candidate.stream_id)
        streamer = session.get(Streamer, stream.streamer_id) if stream.streamer_id else None
        clips.append(
            ClipPerformance(
                upload_id=upload_id,
                streamer=streamer.name if streamer else UNKNOWN_GROUP,
                category=candidate.category or UNKNOWN_GROUP,
                signal_scores=dict(candidate.signal_scores or {}),
                views=metric.views,
                avg_view_pct=metric.avg_view_pct,
                likes=metric.likes,
                shares=metric.shares,
            )
        )
    return clips


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Rank correlation; None when there are too few clips or one side never changes."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < MIN_CORRELATION_SAMPLES:
        return None
    x_ranks, y_ranks = rankdata(x), rankdata(y)
    if np.ptp(x_ranks) == 0 or np.ptp(y_ranks) == 0:
        return None
    return float(np.corrcoef(x_ranks, y_ranks)[0, 1])


def _group_stats(clips: Iterable[ClipPerformance], key: str) -> list[GroupStats]:
    groups: dict[str, list[ClipPerformance]] = {}
    for clip in clips:
        groups.setdefault(getattr(clip, key), []).append(clip)
    stats = [
        GroupStats(
            name=name,
            clips=len(members),
            mean_views=float(np.mean([clip.views for clip in members])),
            median_views=float(np.median([clip.views for clip in members])),
            mean_view_pct=float(np.mean([clip.avg_view_pct for clip in members])),
            likes=sum(clip.likes for clip in members),
            shares=sum(clip.shares for clip in members),
        )
        for name, members in groups.items()
    ]
    return sorted(stats, key=lambda group: -group.mean_views)


def report(session: Session) -> AnalyticsReport:
    clips = latest_performance(session)
    views = [clip.views for clip in clips]
    correlations = {
        name: spearman([clip.signal_scores.get(name, 0.0) for clip in clips], views)
        for name in SIGNAL_NAMES
    }
    return AnalyticsReport(
        clip_count=len(clips),
        by_category=_group_stats(clips, "category"),
        by_streamer=_group_stats(clips, "streamer"),
        correlations=correlations,
    )


def _format_groups(title: str, groups: list[GroupStats]) -> list[str]:
    lines = [title, f"  {'Name':<24}{'Clips':>6}{'Avg views':>12}{'Median':>10}{'Watched %':>11}{'Likes':>8}{'Shares':>8}"]
    for group in groups:
        lines.append(
            f"  {group.name[:23]:<24}{group.clips:>6}{group.mean_views:>12.0f}{group.median_views:>10.0f}"
            f"{group.mean_view_pct:>11.1f}{group.likes:>8}{group.shares:>8}"
        )
    return lines


def format_report(result: AnalyticsReport) -> str:
    if result.clip_count == 0:
        return "No published clips with view numbers yet. Metrics arrive 48 hours after a Short goes public."
    lines = [f"Published clips with view numbers: {result.clip_count}", ""]
    lines += _format_groups("By category", result.by_category) + [""]
    lines += _format_groups("By streamer", result.by_streamer) + [""]
    lines.append("Signal score vs views (Spearman, -1 to 1)")
    for name, value in result.correlations.items():
        lines.append(f"  {name:<20}{'not enough data' if value is None else f'{value:+.2f}'}")
    return "\n".join(lines)


# ---------- weight tuning ----------

def fit_weights(current: dict[str, float], scores: np.ndarray, views: Sequence[float]) -> dict[str, float]:
    """Non-negative fit of log(views) on signal scores, scaled to add up to 1.

    Signals that never vary (for example no heatmap on any clip) carry no evidence,
    so they keep their current weight instead of being pushed to zero.
    """
    names = list(current)
    target = np.log1p(np.asarray(views, dtype=float))
    varying = [index for index in range(len(names)) if np.ptp(scores[:, index]) > 0]
    fitted = dict(current)
    if not varying:
        return fitted
    # Centring both sides is the same as fitting a free intercept alongside non-negative weights.
    columns = scores[:, varying] - scores[:, varying].mean(axis=0)
    coefficients, _ = nnls(columns, target - target.mean())
    if coefficients.sum() <= 0:
        return fitted
    varying_share = sum(current[names[index]] for index in varying)
    for position, index in enumerate(varying):
        fitted[names[index]] = varying_share * coefficients[position] / coefficients.sum()
    return fitted


def round_weights(weights: dict[str, float]) -> dict[str, float]:
    rounded = {name: round(value, WEIGHT_DECIMALS) for name, value in weights.items()}
    largest = max(rounded, key=rounded.get)
    rounded[largest] = round(rounded[largest] + 1.0 - sum(rounded.values()), WEIGHT_DECIMALS)
    return rounded


def blend_weights(
    current: dict[str, float], fitted: dict[str, float], current_share: float = CURRENT_WEIGHT_SHARE
) -> dict[str, float]:
    blended = {name: current_share * current[name] + (1 - current_share) * fitted[name] for name in current}
    total = sum(blended.values())
    return round_weights({name: value / total for name, value in blended.items()})


def _format_weight(value: float) -> str:
    text = f"{value:.{WEIGHT_DECIMALS}f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def replace_signal_weights(text: str, weights: dict[str, float]) -> str:
    """Change only the numbers in the signal_weights block, keeping comments and layout."""
    lines = text.splitlines(keepends=True)
    in_block = False
    replaced: set[str] = set()
    for index, line in enumerate(lines):
        content = line.rstrip("\r\n")
        if re.match(r"^signal_weights:\s*(#.*)?$", content):
            in_block = True
            continue
        if not in_block or not content.strip() or content.lstrip().startswith("#"):
            continue
        if not content[0].isspace():
            break
        match = WEIGHT_LINE.match(content)
        if match and match["name"] in weights:
            ending = line[len(content):]
            lines[index] = (
                f"{match['indent']}{match['name']}:{match['space']}"
                f"{_format_weight(weights[match['name']])}{match['rest']}{ending}"
            )
            replaced.add(match["name"])
    missing = set(weights) - replaced
    if missing:
        raise AnalyticsError(f"Could not find these weights in settings.yaml: {', '.join(sorted(missing))}")
    return "".join(lines)


def write_weights(settings_path: Path, weights: dict[str, float], now: datetime) -> Path:
    """Back up settings.yaml, then write the new weights. Returns the backup path."""
    new_text = replace_signal_weights(settings_path.read_text(encoding="utf-8"), weights)
    temporary = settings_path.with_name(f"{settings_path.name}.tmp")
    temporary.write_text(new_text, encoding="utf-8")
    try:
        load_settings(temporary)
    except ConfigError:
        temporary.unlink(missing_ok=True)
        raise
    backup = settings_path.with_name(f"{settings_path.name}.{now:%Y%m%d-%H%M%S}.bak")
    shutil.copy2(settings_path, backup)
    os.replace(temporary, settings_path)
    return backup


def suggest_weights(
    session: Session,
    settings: Settings,
    apply: bool = False,
    settings_path: Path = SETTINGS_PATH,
    now: datetime | None = None,
) -> WeightSuggestion:
    clips = latest_performance(session)
    current = settings.signal_weights.model_dump()
    suggestion = WeightSuggestion(clip_count=len(clips), current=current)
    if len(clips) < MIN_CLIPS_FOR_WEIGHTS:
        suggestion.notes.append(
            f"Weight tuning starts at {MIN_CLIPS_FOR_WEIGHTS} published clips with view numbers "
            f"(have {len(clips)})."
        )
        return suggestion
    scores = np.array([[clip.signal_scores.get(name, 0.0) for name in current] for clip in clips])
    suggestion.fitted = fit_weights(current, scores, [clip.views for clip in clips])
    suggestion.proposed = blend_weights(current, suggestion.fitted)
    if apply:
        suggestion.backup_path = write_weights(settings_path, suggestion.proposed, now or utc_now())
        suggestion.applied = True
    return suggestion


def format_suggestion(suggestion: WeightSuggestion) -> str:
    lines = list(suggestion.notes)
    if suggestion.proposed is None:
        return "\n".join(lines)
    lines.append(f"Proposed signal weights from {suggestion.clip_count} clips (70% current, 30% fitted):")
    lines.append(f"  {'Signal':<20}{'Current':>9}{'Fitted':>9}{'Proposed':>10}")
    for name, value in suggestion.current.items():
        lines.append(
            f"  {name:<20}{value:>9.3f}{suggestion.fitted[name]:>9.3f}{suggestion.proposed[name]:>10.4f}"
        )
    if suggestion.applied:
        lines.append(f"Saved to settings.yaml. Old file backed up to {suggestion.backup_path}")
    else:
        lines.append("Nothing written. Run with --apply to save these weights.")
    return "\n".join(lines)
