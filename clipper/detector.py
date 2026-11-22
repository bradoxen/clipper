import logging
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from sqlmodel import Session, select

from clipper import downloader
from clipper.config import Settings
from clipper.db import Candidate, CandidateStatus, Stream
from clipper.signals.common import smooth

logger = logging.getLogger(__name__)

SCORE_SMOOTHING_S = 5
VISUAL_SMOOTHING_S = 3
CLIP_PADDING_S = 5.0
MUSIC_REJECT_THRESHOLD = 0.5
MUSIC_REJECTION_REASON = "music: possible copyright claim"
VISUAL_MIN_SCORE = 0.5
GAMEPLAY_VISUAL_WEIGHT = 0.5
CHAT_SIGNALS = ("chat_velocity", "chat_keywords")
MAX_CHAT_DELAY_S = 40
MIN_DELAY_CORRELATION = 0.15

SignalArrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class Moment:
    peak_s: int
    start_s: float
    end_s: float
    total_score: float
    signal_scores: dict[str, float]
    rejection_reason: str | None = None


def active_weights(signals: SignalArrays, weights: dict[str, float]) -> dict[str, float]:
    usable = {
        name: weight
        for name, weight in weights.items()
        if weight > 0 and name in signals and np.any(signals[name] > 0)
    }
    total = sum(usable.values())
    return {name: weight / total for name, weight in usable.items()} if total else {}


def _correlation_at_delay(reaction: np.ndarray, chat: np.ndarray, delay_s: int) -> float:
    earlier = reaction[: len(reaction) - delay_s]
    later = chat[delay_s:]
    if len(earlier) < 2 or earlier.std() == 0 or later.std() == 0:
        return 0.0
    return float(np.corrcoef(earlier, later)[0, 1])


def estimate_chat_delay(signals: SignalArrays, default_delay_s: int) -> int:
    """Chat reacts late, so find how far it trails the streamer's audible reactions."""
    reaction = signals.get("laughter")
    chat = signals.get("chat_keywords")
    if reaction is None or chat is None:
        return default_delay_s
    correlations = [
        _correlation_at_delay(reaction, chat, delay) for delay in range(MAX_CHAT_DELAY_S + 1)
    ]
    best_delay = int(np.argmax(correlations))
    return best_delay if correlations[best_delay] >= MIN_DELAY_CORRELATION else default_delay_s


def align_chat(signals: SignalArrays, delay_s: int) -> SignalArrays:
    aligned = dict(signals)
    for name in CHAT_SIGNALS:
        if name in signals and delay_s > 0:
            values = signals[name]
            shifted = np.zeros_like(values)
            shifted[: len(values) - delay_s] = values[delay_s:]
            aligned[name] = shifted
    return aligned


def total_score(signals: SignalArrays, weights: dict[str, float], length: int) -> np.ndarray:
    total = np.zeros(length, dtype=np.float64)
    for name, weight in weights.items():
        total += weight * signals[name]
    return smooth(total, SCORE_SMOOTHING_S)


def ranked_peaks(score: np.ndarray, min_gap_s: float) -> list[int]:
    peaks, _ = find_peaks(score)
    chosen: list[int] = []
    for peak in sorted(peaks.tolist(), key=lambda index: (-score[index], index)):
        if all(abs(peak - other) >= min_gap_s for other in chosen):
            chosen.append(peak)
    return chosen


def clip_window(peak_s: int, length: int, settings: Settings) -> tuple[float, float]:
    start = max(0.0, peak_s - settings.candidates.pre_s)
    end = min(float(length), peak_s + settings.candidates.post_s)
    # Peaks near the stream's edges still need enough footage for a usable clip.
    shortfall = settings.clip_length.min_s - (end - start)
    if shortfall > 0:
        end = min(float(length), end + shortfall)
        start = max(0.0, end - max(settings.clip_length.min_s, end - start))
    return start, end


def _build_moment(
    peak: int, score: np.ndarray, signals: SignalArrays, settings: Settings
) -> Moment:
    length = len(score)
    start, end = clip_window(peak, length, settings)
    first, last = int(start), max(int(start) + 1, int(end))
    means = {name: round(float(values[first:last].mean()), 4) for name, values in signals.items()}
    rejected = means.get("music", 0.0) > MUSIC_REJECT_THRESHOLD
    return Moment(
        peak_s=peak,
        start_s=start,
        end_s=end,
        total_score=round(float(score[peak]), 4),
        signal_scores=means,
        rejection_reason=MUSIC_REJECTION_REASON if rejected else None,
    )


def _visual_score(signals: SignalArrays, length: int) -> np.ndarray:
    empty = np.zeros(length)
    facecam = signals.get("facecam_reaction", empty)
    gameplay = signals.get("gameplay_action", empty)
    return smooth(np.maximum(facecam, GAMEPLAY_VISUAL_WEIGHT * gameplay), VISUAL_SMOOTHING_S)


def select_moments(
    signals: SignalArrays, settings: Settings, existing_peaks: tuple[float, ...] = ()
) -> list[Moment]:
    length = len(next(iter(signals.values())))
    options = settings.candidates
    delay_s = estimate_chat_delay(signals, options.chat_delay_s)
    logger.info("Chat trails the stream by about %d s", delay_s)
    aligned = align_chat(signals, delay_s)
    weights = active_weights(aligned, settings.signal_weights.model_dump())
    if not weights:
        return []
    score = total_score(aligned, weights, length)
    main_peaks = ranked_peaks(score, options.min_gap_s)
    visual = _visual_score(aligned, length)
    visual_peaks = [
        peak for peak in ranked_peaks(visual, options.min_gap_s) if visual[peak] >= VISUAL_MIN_SCORE
    ]

    taken = list(existing_peaks)
    accepted: list[Moment] = []
    rejected: list[Moment] = []
    open_slots = options.top_k - len(existing_peaks)

    def take_from(peaks: list[int], limit: int) -> None:
        added = 0
        for peak in peaks:
            if added >= limit or len(accepted) >= open_slots:
                return
            if any(abs(peak - other) < options.min_gap_s for other in taken):
                continue
            moment = _build_moment(peak, score, aligned, settings)
            taken.append(peak)
            if moment.rejection_reason:
                rejected.append(moment)
                continue
            accepted.append(moment)
            added += 1

    # Quiet visual moments score low overall, so they get places of their own.
    take_from(main_peaks, max(0, open_slots - options.visual_slots))
    take_from(visual_peaks, options.visual_slots)
    take_from(main_peaks, open_slots)
    return accepted + rejected


def stream_candidates(stream: Stream, session: Session) -> list[Candidate]:
    query = select(Candidate).where(Candidate.stream_id == stream.id)
    return sorted(session.exec(query).all(), key=lambda row: -row.total_score)


def detect_candidates(
    stream: Stream, session: Session, settings: Settings, signals: SignalArrays
) -> list[Candidate]:
    def action() -> None:
        existing = tuple(row.peak_t for row in stream_candidates(stream, session))
        for moment in select_moments(signals, settings, existing):
            session.add(
                Candidate(
                    stream_id=stream.id,
                    peak_t=moment.peak_s,
                    start_s=moment.start_s,
                    end_s=moment.end_s,
                    total_score=moment.total_score,
                    signal_scores=moment.signal_scores,
                    rejection_reason=moment.rejection_reason,
                    status=CandidateStatus.candidate,
                )
            )

    downloader.run_step(session, stream, "detecting", "detected", action)
    return stream_candidates(stream, session)


def cut_candidate_clips(stream: Stream, session: Session) -> int:
    """Download each moment with padding. Returns how many clips could not be cut."""
    failures = 0

    def action() -> None:
        nonlocal failures
        duration = stream.duration_s
        for candidate in stream_candidates(stream, session):
            if candidate.rejection_reason or candidate.raw_clip_path:
                continue
            clip_start = max(0.0, candidate.start_s - CLIP_PADDING_S)
            clip_end = min(duration, candidate.end_s + CLIP_PADDING_S)
            try:
                path = downloader.download_segment(stream, clip_start, clip_end)
            except Exception as error:
                # One bad clip should not throw away the other fourteen.
                logger.warning("Could not cut clip at %.0f s: %s", candidate.peak_t, error)
                failures += 1
                continue
            candidate.clip_start_s = clip_start
            candidate.clip_end_s = clip_end
            candidate.raw_clip_path = str(path)
            session.add(candidate)
            session.commit()

    downloader.run_step(session, stream, "cutting_clips", "clips_ready", action)
    return failures


def top_contributing_signal(candidate: Candidate, settings: Settings) -> str:
    weights = settings.signal_weights.model_dump()
    contributions = {
        name: weight * candidate.signal_scores.get(name, 0.0) for name, weight in weights.items()
    }
    return max(contributions, key=contributions.get)
