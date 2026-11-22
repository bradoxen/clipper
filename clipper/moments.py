"""Add a moment by timestamp, without downloading or scoring the whole stream."""

import re

from sqlmodel import Session, select

from clipper import detector, downloader
from clipper.db import Candidate, CandidateStatus, Stream

TIMESTAMP_PATTERN = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")


def parse_timestamp(value: str) -> float:
    """Accept seconds ("754.5"), MM:SS ("12:34") or HH:MM:SS ("1:02:03")."""
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        match = TIMESTAMP_PATTERN.fullmatch(text)
        if match is None:
            raise ValueError(f"Not a time: {value}") from None
        hours, minutes, rest = match.groups()
        seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(rest)
    if seconds < 0:
        raise ValueError(f"Time cannot be negative: {value}")
    return seconds


def add_moment(session: Session, url: str, start_s: float, end_s: float) -> Candidate:
    """Register the stream if needed, save the moment as a candidate and download only its clip."""
    if end_s <= start_s:
        raise ValueError("The end must come after the start")
    stream = downloader.register_stream(session, url)
    if stream.duration_s and end_s > stream.duration_s:
        raise ValueError(f"The stream is only {stream.duration_s:.0f} s long")
    existing = session.exec(
        select(Candidate).where(
            Candidate.stream_id == stream.id, Candidate.start_s == start_s, Candidate.end_s == end_s
        )
    ).first()
    if existing is not None:
        return existing

    clip_start = max(0.0, start_s - detector.CLIP_PADDING_S)
    clip_end = end_s + detector.CLIP_PADDING_S
    if stream.duration_s:
        clip_end = min(stream.duration_s, clip_end)
    candidate = Candidate(
        stream_id=stream.id,
        peak_t=round((start_s + end_s) / 2, 3),
        start_s=start_s,
        end_s=end_s,
        total_score=0.0,
        signal_scores={},
        status=CandidateStatus.candidate,
    )
    session.add(candidate)
    session.commit()
    session.refresh(candidate)

    path = downloader.download_segment(stream, clip_start, clip_end)
    candidate.clip_start_s = clip_start
    candidate.clip_end_s = clip_end
    candidate.raw_clip_path = str(path)
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    return candidate


def stream_for(session: Session, candidate: Candidate) -> Stream:
    return session.exec(select(Stream).where(Stream.id == candidate.stream_id)).one()
