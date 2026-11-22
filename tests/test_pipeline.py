import logging
import sys
import types
from datetime import datetime, timedelta, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session, select
from typer.testing import CliRunner

from clipper import ai_judge, analytics, db, detector, downloader, pipeline, transcribe, watcher
from clipper.cli import app
from clipper.config import Settings, load_settings
from clipper.db import Candidate, CandidateStatus, Stream, Streamer, Upload, get_engine, init_db
from clipper.editor import render
from clipper.signals import store as signal_store

NOW = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
runner = CliRunner()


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
def settings() -> Settings:
    return load_settings()


@pytest.fixture
def streamer(session: Session) -> Streamer:
    row = Streamer(name="Approved", channel_id="UC" + "a" * 22, handle="approved", allows_clipping=True)
    session.add(row)
    session.commit()
    return row


def add_stream(session: Session, video_id: str, status: str, streamer_id: int | None, **fields: Any) -> Stream:
    stream = Stream(video_id=video_id, title="GTA 6 stream", status=status, streamer_id=streamer_id, **fields)
    session.add(stream)
    session.commit()
    return stream


def add_candidate(session: Session, stream: Stream, status: CandidateStatus, **fields: Any) -> Candidate:
    values = {"peak_t": 10, "start_s": 0, "end_s": 20, "total_score": 0.5} | fields
    candidate = Candidate(stream_id=stream.id, status=status, **values)
    session.add(candidate)
    session.commit()
    return candidate


class FakeStages:
    """Stand-ins for the slow real steps. Each one records its call and moves the status on like the real step."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, session: Session) -> None:
        self.calls: list[tuple[str, str]] = []
        self.session = session
        self.failing_downloads: set[str] = set()
        self.pending: dict[int, list[Candidate]] = {}
        monkeypatch.setattr(downloader, "process_stream", self.process_stream)
        monkeypatch.setattr(signal_store, "extract_signals", self.extract_signals)
        monkeypatch.setattr(detector, "detect_candidates", self.detect_candidates)
        monkeypatch.setattr(detector, "cut_candidate_clips", self.cut)
        monkeypatch.setattr(transcribe, "transcribe_candidates", self.transcribe)
        monkeypatch.setattr(ai_judge, "has_credentials", lambda: True)
        monkeypatch.setattr(ai_judge, "pending_candidates", lambda stream, _session: [object()])
        monkeypatch.setattr(ai_judge, "judge_candidates", self.judge)
        monkeypatch.setattr(render, "render_final", self.render)

    def _step(self, name: str, stream: Stream, status: str) -> None:
        self.calls.append((name, stream.video_id))
        stream.status = status
        self.session.add(stream)
        self.session.commit()

    def process_stream(self, session: Session, url: str) -> Stream:
        stream = session.exec(select(Stream).where(Stream.video_id == downloader.parse_video_id(url))).one()
        if stream.video_id in self.failing_downloads:
            stream.status, stream.error = "failed", "network down"
            session.add(stream)
            session.commit()
            raise RuntimeError("network down")
        self._step("download", stream, "downloaded")
        return stream

    def extract_signals(self, stream: Stream, session: Session, settings: Settings, force: bool = False) -> dict[str, np.ndarray]:
        self._step("signals", stream, "signals_done")
        return {"loudness": np.zeros(10)}

    def detect_candidates(self, stream: Stream, session: Session, settings: Settings, signals: Any) -> list[Candidate]:
        self._step("detect", stream, "detected")
        return detector.stream_candidates(stream, session)

    def cut(self, stream: Stream, session: Session) -> int:
        self._step("cut", stream, "clips_ready")
        return 0

    def transcribe(self, stream: Stream, session: Session, settings: Settings) -> int:
        self._step("transcribe", stream, "transcribed")
        return 0

    def judge(self, stream: Stream, session: Session, settings: Settings, signals: Any) -> Any:
        self._step("judge", stream, "judged")
        for candidate in detector.stream_candidates(stream, session):
            if candidate.status is CandidateStatus.candidate:
                candidate.status = CandidateStatus.ai_passed
                session.add(candidate)
        session.commit()

    def render(self, candidate: Candidate, stream: Stream, session: Session) -> Path:
        self.calls.append(("render", stream.video_id))
        candidate.status = CandidateStatus.rendered
        session.add(candidate)
        session.commit()
        return Path(f"{candidate.id}.mp4")

    def names_for(self, video_id: str) -> list[str]:
        return [name for name, called_for in self.calls if called_for == video_id]


@pytest.fixture
def stages(monkeypatch: pytest.MonkeyPatch, session: Session) -> FakeStages:
    return FakeStages(monkeypatch, session)


@pytest.fixture
def fake_scheduler(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    module = types.SimpleNamespace(live_flags=[])
    module.assign_slots = lambda session, settings: [Upload(candidate_id=1, publish_at=NOW)]

    def upload_due(session: Session, settings: Settings, live: bool) -> list[Upload]:
        module.live_flags.append(live)
        return []

    module.upload_due = upload_due
    monkeypatch.setitem(sys.modules, "clipper.scheduler", module)
    monkeypatch.setattr(watcher, "watch_once", lambda session, settings, streamers: [])
    return module


def test_a_new_stream_runs_every_stage(session: Session, settings: Settings, streamer: Streamer, stages: FakeStages) -> None:
    stream = add_stream(session, "aaaaaaaaaaa", "queued", streamer.id)
    add_candidate(session, stream, CandidateStatus.candidate)

    progress = pipeline.advance_stream(stream, session, settings)

    assert stages.names_for("aaaaaaaaaaa") == ["download", "signals", "detect", "cut", "transcribe", "judge", "render"]
    assert progress.rendered == 1
    assert stream.status == "judged"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("downloading_chat", ["download", "signals", "detect", "cut", "transcribe", "judge"]),
        ("detected", ["cut", "transcribe", "judge"]),
        ("clips_ready", ["transcribe", "judge"]),
        ("judging", ["judge"]),
        ("judged", []),
    ],
)
def test_a_stream_resumes_where_it_stopped(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages, status: str, expected: list[str]
) -> None:
    stream = add_stream(session, "bbbbbbbbbbb", status, streamer.id)

    pipeline.advance_stream(stream, session, settings)

    assert stages.names_for("bbbbbbbbbbb") == expected


def test_loading_saved_signals_does_not_move_the_status_back(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages, tmp_path: Path
) -> None:
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"x")
    stream = add_stream(session, "ccccccccccc", "transcribed", streamer.id, wav_path=str(wav))

    signals = pipeline._load_signals(stream, session, settings)

    assert "loudness" in signals
    assert stream.status == "transcribed"


def test_one_failing_stream_does_not_stop_the_others(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages
) -> None:
    add_stream(session, "failingxxxx", "queued", streamer.id)
    add_stream(session, "workingxxxx", "queued", streamer.id)
    stages.failing_downloads.add("failingxxxx")
    summary = pipeline.CycleSummary()

    pipeline.advance_streams(session, settings, summary)

    assert summary.failed_streams == ["failingxxxx"]
    assert summary.streams_advanced == 1
    assert stages.names_for("workingxxxx")[-1] == "judge"
    failed = session.exec(select(Stream).where(Stream.video_id == "failingxxxx")).one()
    assert (failed.status, failed.error) == ("failed", "network down")


def test_an_unexpected_error_marks_only_that_stream_failed(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = add_stream(session, "brokenxxxxx", "transcribed", streamer.id)
    add_stream(session, "finexxxxxxx", "transcribed", streamer.id)

    def judge(stream: Stream, *_: Any) -> None:
        if stream.video_id == "brokenxxxxx":
            raise KeyError("bad verdict")
        stages.judge(stream, *_)

    monkeypatch.setattr(ai_judge, "judge_candidates", judge)
    summary = pipeline.CycleSummary()

    pipeline.advance_streams(session, settings, summary)

    session.refresh(broken)
    assert broken.status == "failed" and "bad verdict" in broken.error
    assert summary.failed_streams == ["brokenxxxxx"]
    assert stages.names_for("finexxxxxxx") == ["judge"]


def test_failed_and_unapproved_streams_are_left_alone(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages
) -> None:
    add_stream(session, "oldfailxxxx", "failed", streamer.id)
    add_stream(session, "handaddedxx", "queued", None)
    summary = pipeline.CycleSummary()

    pipeline.advance_streams(session, settings, summary)

    assert stages.calls == []
    assert summary.failed_streams == ["oldfailxxxx"]
    assert summary.streams_not_approved == 1


def test_chat_judging_exports_once_and_imports_verdicts(
    session: Session, settings: Settings, streamer: Streamer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stream = add_stream(session, "chatjudgexx", "transcribed", streamer.id)
    waiting = add_candidate(session, stream, CandidateStatus.candidate)
    exports: list[str] = []
    monkeypatch.setattr(ai_judge, "has_credentials", lambda: False)
    monkeypatch.setattr(ai_judge, "JUDGE_QUEUE_DIR", tmp_path / "queue")
    monkeypatch.setattr(ai_judge, "import_chat_verdicts", lambda *_: (ai_judge.JudgeReport(), []))
    monkeypatch.setattr(ai_judge, "pending_candidates", lambda *_: [waiting] if waiting.status is CandidateStatus.candidate else [])

    def export(stream: Stream, *_: Any) -> list[Path]:
        exports.append(stream.video_id)
        folder = ai_judge.queue_directory(stream, waiting)
        folder.mkdir(parents=True)
        (folder / ai_judge.SHEET_FILE_NAME).write_bytes(b"jpg")
        return [folder]

    monkeypatch.setattr(ai_judge, "export_for_chat_judging", export)

    assert pipeline.judge_stream(stream, session, settings, dict) == 1
    assert pipeline.judge_stream(stream, session, settings, dict) == 1
    assert exports == ["chatjudgexx"]
    assert stream.status == "transcribed"

    waiting.status = CandidateStatus.ai_passed
    assert pipeline.judge_stream(stream, session, settings, dict) == 0
    assert stream.status == "judged"


def test_heatmap_arrival_adds_only_new_moments(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"x")
    with_new = add_stream(session, "newmomentsx", "judged", streamer.id, wav_path=str(wav), created_at=NOW - timedelta(hours=3))
    nothing_new = add_stream(session, "samemoments", "judged", streamer.id, wav_path=str(wav), created_at=NOW - timedelta(hours=3))
    too_old = add_stream(session, "tooldxxxxxx", "judged", streamer.id, wav_path=str(wav), created_at=NOW - timedelta(hours=30))
    for stream in (with_new, nothing_new, too_old):
        add_candidate(session, stream, CandidateStatus.rendered)
    checked: list[str] = []

    def refetch(stream: Stream, _session: Session) -> bool:
        checked.append(stream.video_id)
        return True

    def detect(stream: Stream, session: Session, *_: Any) -> list[Candidate]:
        stages.calls.append(("detect", stream.video_id))
        stream.status = "detected"
        if stream.video_id == "newmomentsx":
            add_candidate(session, stream, CandidateStatus.candidate, peak_t=500)
        return detector.stream_candidates(stream, session)

    monkeypatch.setattr(downloader, "refetch_heatmap", refetch)
    monkeypatch.setattr(detector, "detect_candidates", detect)

    added = pipeline.refetch_missing_heatmaps(session, settings, NOW)

    assert added == 1
    assert sorted(checked) == ["newmomentsx", "samemoments"]
    assert with_new.status == "detected"
    assert nothing_new.status == "judged"


def _old_stream_with_files(session: Session, streamer: Streamer, vods: Path, clips: Path, renders: Path) -> list[Path]:
    stream = add_stream(session, "oldstreamxx", "judged", streamer.id, created_at=NOW - timedelta(days=10))
    directory = vods / "oldstreamxx"
    directory.mkdir(parents=True)
    for name in ("audio.m4a", "audio.wav", "analysis.mp4", "analysis.mp4.part", "live_chat.json", "signals.npz"):
        (directory / name).write_bytes(b"0" * 100)
    clips.mkdir()
    renders.mkdir()
    rejected_clip, review_clip, final_render = clips / "1_40.mp4", clips / "2_40.mp4", renders / "2.mp4"
    for path in (rejected_clip, review_clip, final_render):
        path.write_bytes(b"0" * 10)
    add_candidate(session, stream, CandidateStatus.ai_rejected, raw_clip_path=str(rejected_clip))
    add_candidate(session, stream, CandidateStatus.rendered, raw_clip_path=str(review_clip), render_path=str(final_render))
    add_stream(session, "newstreamxx", "judged", streamer.id, created_at=NOW - timedelta(days=1))
    (vods / "newstreamxx").mkdir()
    (vods / "newstreamxx" / "audio.wav").write_bytes(b"0")
    return [directory / "audio.m4a", directory / "audio.wav", directory / "analysis.mp4",
            directory / "analysis.mp4.part", rejected_clip]


def test_cleanup_only_reports_until_confirmed(
    session: Session, settings: Settings, streamer: Streamer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    expected = _old_stream_with_files(session, streamer, tmp_path / "vods", tmp_path / "clips", tmp_path / "renders")
    everything_before = sorted(tmp_path.rglob("*"))

    cleanup = pipeline.cleanup_old_files(session, settings, NOW)

    assert sorted(cleanup.files) == sorted(expected)
    assert cleanup.total_bytes == 410
    assert not cleanup.deleted
    assert sorted(tmp_path.rglob("*")) == everything_before
    assert "report only" in pipeline.format_summary(pipeline.CycleSummary(cleanup=cleanup), settings.keep_days)


def test_confirmed_cleanup_keeps_renders_chat_and_database_rows(
    session: Session, settings: Settings, streamer: Streamer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    expected = _old_stream_with_files(session, streamer, tmp_path / "vods", tmp_path / "clips", tmp_path / "renders")
    confirmed = settings.model_copy(update={"cleanup_confirmed": True})

    cleanup = pipeline.cleanup_old_files(session, confirmed, NOW)

    assert cleanup.deleted and not cleanup.errors
    assert not any(path.exists() for path in expected)
    assert (tmp_path / "renders" / "2.mp4").exists()
    assert (tmp_path / "clips" / "2_40.mp4").exists()
    assert (tmp_path / "vods" / "oldstreamxx" / "live_chat.json").exists()
    assert (tmp_path / "vods" / "newstreamxx" / "audio.wav").exists()
    assert len(session.exec(select(Candidate)).all()) == 2


def test_run_cycle_keeps_uploads_dry_run_unless_auto_upload_and_live(
    session: Session, settings: Settings, fake_scheduler: types.SimpleNamespace
) -> None:
    pipeline.run_cycle(session, settings, [], live=False, now=NOW)
    summary = pipeline.run_cycle(session, settings, [], live=True, now=NOW)
    pipeline.run_cycle(session, settings.model_copy(update={"auto_upload": True}), [], live=False, now=NOW)
    live_summary = pipeline.run_cycle(session, settings.model_copy(update={"auto_upload": True}), [], live=True, now=NOW)

    assert fake_scheduler.live_flags == [False, False, False, True]
    assert any("auto_upload is false" in problem for problem in summary.problems)
    assert live_summary.live_uploads


def test_run_cycle_summary_counts_and_survives_a_broken_stage(
    session: Session, settings: Settings, streamer: Streamer, stages: FakeStages,
    fake_scheduler: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = add_stream(session, "cyclexxxxxx", "transcribed", streamer.id)
    add_candidate(session, stream, CandidateStatus.candidate)
    add_candidate(session, stream, CandidateStatus.rendered)
    monkeypatch.setattr(watcher, "watch_once", lambda *_: [stream])

    def broken_upload(*_: Any, **__: Any) -> list[Upload]:
        raise RuntimeError("Google is down")

    fake_scheduler.upload_due = broken_upload
    monkeypatch.setattr(analytics, "fetch_metrics", lambda *_, **__: 2)

    summary = pipeline.run_cycle(session, settings, [], now=NOW)

    assert (summary.new_streams, summary.clips_rendered, summary.waiting_for_review) == (1, 1, 2)
    assert (summary.uploads_scheduled, summary.uploads_sent, summary.metrics_fetched) == (1, 0, 2)
    assert summary.problems == ["upload: Google is down"]
    assert summary.cleanup is not None
    text = pipeline.format_summary(summary, settings.keep_days)
    for line in ("New streams: 1", "Clips rendered: 1", "Clips waiting for review: 2", "Uploads scheduled: 1"):
        assert line in text


def test_run_cycle_without_the_uploader_still_finishes(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watcher, "watch_once", lambda *_: [])
    monkeypatch.setitem(sys.modules, "clipper.scheduler", None)

    summary = pipeline.run_cycle(session, settings, [], now=NOW)

    assert [problem.split(":")[0] for problem in summary.problems] == ["schedule", "upload"]
    assert summary.cleanup is not None


def test_cycle_logging_writes_a_daily_file(tmp_path: Path) -> None:
    root = logging.getLogger()
    try:
        log_path = pipeline.configure_cycle_logging(tmp_path / "logs")
        pipeline.configure_cycle_logging(tmp_path / "logs")
        logging.getLogger("clipper.test").info("hello from the cycle")
        handlers = [handler for handler in root.handlers if isinstance(handler, TimedRotatingFileHandler)]
        assert len(handlers) == 1 and handlers[0].when == "MIDNIGHT"
        handlers[0].flush()
        assert "hello from the cycle" in log_path.read_text(encoding="utf-8")
    finally:
        for handler in [h for h in root.handlers if isinstance(h, TimedRotatingFileHandler)]:
            root.removeHandler(handler)
            handler.close()


def test_run_command_prints_the_cycle_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", tmp_path / "data" / "clipper.db")
    monkeypatch.setattr(downloader, "check_required_tools", lambda: None)
    monkeypatch.setattr(pipeline, "configure_cycle_logging", lambda: tmp_path / "clipper.log")
    received: list[bool] = []

    def fake_cycle(session: Session, settings: Settings, streamers: Any, live: bool) -> pipeline.CycleSummary:
        received.append(live)
        return pipeline.CycleSummary(new_streams=2, uploads_scheduled=1)

    monkeypatch.setattr(pipeline, "run_cycle", fake_cycle)

    result = runner.invoke(app, ["run"])

    assert result.exit_code == 0, result.output
    assert received == [False]
    assert "New streams: 2" in result.output
    assert "Uploads scheduled: 1" in result.output


def test_run_loop_uses_15_minutes_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", tmp_path / "data" / "clipper.db")
    monkeypatch.setattr(downloader, "check_required_tools", lambda: None)
    monkeypatch.setattr(pipeline, "configure_cycle_logging", lambda: tmp_path / "clipper.log")
    intervals: list[float] = []
    monkeypatch.setattr(watcher, "watch_loop", lambda _run, interval: intervals.append(interval))

    result = runner.invoke(app, ["run", "--loop"])

    assert result.exit_code == 0, result.output
    assert intervals == [900]
