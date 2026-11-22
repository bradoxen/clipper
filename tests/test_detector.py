from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from clipper import detector, downloader
from clipper.config import Settings, load_settings
from clipper.db import Candidate, CandidateStatus, Stream, get_engine, init_db

LENGTH = 3000
SIGNAL_NAMES = (
    "chat_velocity", "chat_keywords", "loudness", "laughter", "music",
    "heatmap", "facecam_reaction", "gameplay_action",
)


def empty_signals(length: int = LENGTH) -> dict[str, np.ndarray]:
    return {name: np.zeros(length, dtype=np.float32) for name in SIGNAL_NAMES}


def add_spike(values: np.ndarray, second: int, height: float = 1.0, width: int = 3) -> None:
    values[second:second + width] = height


@pytest.fixture
def settings() -> Settings:
    loaded = load_settings()
    loaded.candidates.top_k = 3
    loaded.candidates.visual_slots = 0
    return loaded


def peaks_of(moments: list[detector.Moment]) -> list[int]:
    return [moment.peak_s for moment in moments if moment.rejection_reason is None]


def near(actual: int, expected: int, tolerance: int = 4) -> bool:
    return abs(actual - expected) <= tolerance


def test_known_spikes_are_found_strongest_first(settings: Settings) -> None:
    signals = empty_signals()
    add_spike(signals["laughter"], 500, 0.5)
    add_spike(signals["laughter"], 1500, 1.0)
    add_spike(signals["laughter"], 2500, 0.8)

    peaks = peaks_of(detector.select_moments(signals, settings))

    assert near(peaks[0], 1500) and near(peaks[1], 2500) and near(peaks[2], 500)


def test_peaks_respect_the_minimum_gap(settings: Settings) -> None:
    signals = empty_signals()
    add_spike(signals["laughter"], 1000, 1.0)
    add_spike(signals["laughter"], 1030, 0.9)
    add_spike(signals["laughter"], 2000, 0.5)

    peaks = peaks_of(detector.select_moments(signals, settings))

    assert len(peaks) == 2
    assert abs(peaks[0] - peaks[1]) >= settings.candidates.min_gap_s


def test_only_top_k_moments_are_kept(settings: Settings) -> None:
    signals = empty_signals()
    for index in range(10):
        add_spike(signals["loudness"], 100 + index * 200, 1.0 - index * 0.05)

    assert len(peaks_of(detector.select_moments(signals, settings))) == 3


def test_music_window_is_rejected_and_replaced(settings: Settings) -> None:
    settings.candidates.top_k = 1
    signals = empty_signals()
    add_spike(signals["laughter"], 1000, 1.0)
    add_spike(signals["laughter"], 2000, 0.6)
    signals["music"][970:1010] = 0.9

    moments = detector.select_moments(signals, settings)

    assert near(peaks_of(moments)[0], 2000)
    rejected = [moment for moment in moments if moment.rejection_reason]
    assert near(rejected[0].peak_s, 1000)
    assert "music" in rejected[0].rejection_reason


def test_empty_signals_are_dropped_and_weights_renormalized() -> None:
    signals = empty_signals()
    add_spike(signals["laughter"], 10)
    add_spike(signals["loudness"], 20)

    weights = detector.active_weights(signals, load_settings().signal_weights.model_dump())

    assert set(weights) == {"laughter", "loudness"}
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["laughter"] / weights["loudness"] == pytest.approx(0.20 / 0.15)


def test_all_empty_signals_give_no_moments(settings: Settings) -> None:
    assert detector.select_moments(empty_signals(), settings) == []


def test_quiet_visual_moment_gets_a_reserved_place(settings: Settings) -> None:
    settings.candidates.visual_slots = 1
    signals = empty_signals()
    for index in range(6):
        add_spike(signals["laughter"], 200 + index * 300, 1.0)
    add_spike(signals["facecam_reaction"], 2800, 0.9, width=4)

    peaks = peaks_of(detector.select_moments(signals, settings))

    assert len(peaks) == 3
    assert any(near(peak, 2800) for peak in peaks)


def test_weak_visual_moment_does_not_take_a_reserved_place(settings: Settings) -> None:
    settings.candidates.visual_slots = 1
    signals = empty_signals()
    for index in range(6):
        add_spike(signals["laughter"], 200 + index * 300, 1.0)
    add_spike(signals["facecam_reaction"], 2800, 0.2, width=4)

    assert not any(near(peak, 2800) for peak in peaks_of(detector.select_moments(signals, settings)))


def test_chat_delay_is_measured_from_the_stream() -> None:
    rng = np.random.default_rng(8)
    signals = empty_signals()
    laughter = (rng.random(LENGTH) > 0.97).astype(np.float32)
    signals["laughter"] = laughter
    signals["chat_keywords"] = np.roll(laughter, 19)

    assert detector.estimate_chat_delay(signals, 15) == 19


def test_default_delay_is_used_when_nothing_can_be_measured() -> None:
    assert detector.estimate_chat_delay(empty_signals(), 15) == 15


def test_chat_spike_is_moved_back_to_the_moment_it_reacts_to(settings: Settings) -> None:
    signals = empty_signals()
    rng = np.random.default_rng(9)
    laughter = (rng.random(LENGTH) > 0.98).astype(np.float32)
    signals["laughter"] = laughter
    signals["chat_keywords"] = np.roll(laughter, 12)

    aligned = detector.align_chat(signals, 12)

    assert np.corrcoef(aligned["chat_keywords"][:-12], laughter[:-12])[0, 1] > 0.99


def test_window_uses_settings_and_stays_inside_the_stream(settings: Settings) -> None:
    assert detector.clip_window(1000, LENGTH, settings) == (975.0, 1008.0)
    start, end = detector.clip_window(2, LENGTH, settings)
    assert start == 0
    assert end >= settings.clip_length.min_s
    start, end = detector.clip_window(LENGTH - 1, LENGTH, settings)
    assert end == LENGTH
    assert end - start >= settings.clip_length.min_s


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    with Session(engine) as database_session:
        yield database_session


@pytest.fixture
def stream(session: Session) -> Stream:
    row = Stream(video_id="abc12345678", title="t", duration_s=float(LENGTH))
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def spiky_signals() -> dict[str, np.ndarray]:
    signals = empty_signals()
    add_spike(signals["laughter"], 1000, 1.0)
    add_spike(signals["laughter"], 2000, 0.7)
    add_spike(signals["laughter"], 2990, 0.5)
    return signals


def test_moments_are_saved_as_candidates(
    session: Session, stream: Stream, settings: Settings
) -> None:
    rows = detector.detect_candidates(stream, session, settings, spiky_signals())

    assert len(rows) == 3
    assert rows[0].status is CandidateStatus.candidate
    assert rows[0].total_score >= rows[1].total_score
    assert rows[0].signal_scores["laughter"] > 0
    assert set(rows[0].signal_scores) == set(SIGNAL_NAMES)
    assert stream.status == "detected"


def test_detecting_again_adds_no_duplicates(
    session: Session, stream: Stream, settings: Settings
) -> None:
    detector.detect_candidates(stream, session, settings, spiky_signals())
    detector.detect_candidates(stream, session, settings, spiky_signals())

    assert len(session.exec(select(Candidate)).all()) == 3


def test_clips_are_cut_with_padding_inside_the_stream(
    session: Session, stream: Stream, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[tuple[float, float]] = []

    def fake_segment(_stream: Stream, start: float, end: float) -> Path:
        requested.append((start, end))
        return Path(f"{start}_{end}.mp4")

    monkeypatch.setattr(downloader, "download_segment", fake_segment)
    rows = detector.detect_candidates(stream, session, settings, spiky_signals())

    assert detector.cut_candidate_clips(stream, session) == 0

    assert len(requested) == 3
    for row in rows:
        assert row.clip_start_s == max(0, row.start_s - 5)
        assert row.clip_end_s == min(LENGTH, row.end_s + 5)
        assert row.raw_clip_path
    assert max(end for _, end in requested) <= LENGTH
    assert stream.status == "clips_ready"


def test_rejected_moments_are_not_downloaded(
    session: Session, stream: Stream, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.candidates.top_k = 1
    signals = spiky_signals()
    signals["music"][970:1010] = 0.9
    requested: list[float] = []

    def fake_segment(_stream: Stream, start: float, end: float) -> Path:
        requested.append(start)
        return Path("clip.mp4")

    monkeypatch.setattr(downloader, "download_segment", fake_segment)
    detector.detect_candidates(stream, session, settings, signals)
    detector.cut_candidate_clips(stream, session)

    assert len(requested) == 1
    assert requested[0] > 1100


def test_one_failed_clip_does_not_stop_the_rest_and_can_be_retried(
    session: Session, stream: Stream, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[float] = []

    def flaky_segment(_stream: Stream, start: float, end: float) -> Path:
        calls.append(start)
        if len(calls) == 1:
            raise RuntimeError("network failed")
        return Path(f"{start}.mp4")

    monkeypatch.setattr(downloader, "download_segment", flaky_segment)
    detector.detect_candidates(stream, session, settings, spiky_signals())

    assert detector.cut_candidate_clips(stream, session) == 1
    assert detector.cut_candidate_clips(stream, session) == 0
    assert len(calls) == 4


def test_top_contributing_signal_uses_weights() -> None:
    settings = load_settings()
    candidate = Candidate(
        stream_id=1, peak_t=1, start_s=0, end_s=9, total_score=1,
        signal_scores={"gameplay_action": 0.9, "laughter": 0.5, "music": 1.0},
    )

    assert detector.top_contributing_signal(candidate, settings) == "laughter"
