import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from clipper import ai_judge, db, detector, downloader, moments, transcribe, watcher
from clipper.cli import STUB_COMMANDS, app, configure_console
from clipper.db import Candidate, CandidateStatus, Stream
from clipper.signals import store as signal_store

runner = CliRunner()


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data" / "clipper.db"
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", path)
    monkeypatch.setattr(downloader, "check_required_tools", lambda: None)
    return path


def test_init_db_command_creates_database(db_path: Path) -> None:
    result = runner.invoke(app, ["init-db"])

    assert result.exit_code == 0
    assert db_path.is_file()


@pytest.mark.parametrize("command", STUB_COMMANDS)
def test_stub_commands_say_not_implemented(command: str) -> None:
    result = runner.invoke(app, [command])

    assert result.exit_code == 0
    assert "not implemented" in result.output


def test_watch_reports_new_streams(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_watch(*_: Any) -> list[Stream]:
        return [Stream(video_id="abc12345678", title="GTA 6 stream")]

    monkeypatch.setattr(watcher, "watch_once", fake_watch)

    result = runner.invoke(app, ["watch"])

    assert result.exit_code == 0
    assert "New streams queued: 1" in result.output
    assert "abc12345678" in result.output


def test_watch_loop_uses_the_requested_interval(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[float] = []

    def fake_loop(_run_pass: Any, interval_s: float) -> None:
        received.append(interval_s)
        raise KeyboardInterrupt

    monkeypatch.setattr(watcher, "watch_loop", fake_loop)

    result = runner.invoke(app, ["watch", "--loop", "--interval", "120"])

    assert result.exit_code == 0
    assert received == [120]
    assert "Stopped." in result.output


def test_watch_rejects_very_short_interval(db_path: Path) -> None:
    assert runner.invoke(app, ["watch", "--interval", "5"]).exit_code != 0


def test_process_reports_downloaded_files(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"x" * 2_000_000)

    def fake_process(_session: Any, _url: str) -> Stream:
        return Stream(
            video_id="abc12345678", title="Stream", status="downloaded", audio_path=str(audio),
        )

    monkeypatch.setattr(downloader, "process_stream", fake_process)
    monkeypatch.setattr(signal_store, "extract_signals", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(detector, "detect_candidates", lambda *_args: [object(), object()])
    monkeypatch.setattr(detector, "cut_candidate_clips", lambda *_args: 1)
    monkeypatch.setattr(transcribe, "transcribe_candidates", lambda *_args: 2)
    monkeypatch.setattr(ai_judge, "has_credentials", lambda: True)
    monkeypatch.setattr(ai_judge, "judge_candidates", lambda *_args: ai_judge.JudgeReport())

    result = runner.invoke(app, ["process", "https://youtu.be/abc12345678"])

    assert result.exit_code == 0
    assert "Moments found: 2, clips that failed: 1" in result.output
    assert "Status: downloaded" in result.output
    assert "(2.0 MB)" in result.output
    assert "Heatmap: none" in result.output


def test_process_rejects_a_bad_link_cleanly(db_path: Path) -> None:
    result = runner.invoke(app, ["process", "not-a-link"])

    assert result.exit_code == 1
    assert "Not a YouTube video link" in result.output


def test_signals_prints_top_moments(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db.init_db(db_path)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        session.add(Stream(video_id="abc12345678", title="Stream"))
        session.commit()
    engine.dispose()
    values = np.zeros(100, dtype=np.float32)
    values[65] = 0.8
    monkeypatch.setattr(
        signal_store, "extract_signals", lambda *_args, **_kwargs: {"loudness": values}
    )

    result = runner.invoke(app, ["signals", "abc12345678"])

    assert result.exit_code == 0
    assert "loudness: 00:01:05 (0.80)" in result.output


def test_signals_rejects_an_unknown_stream(db_path: Path) -> None:
    result = runner.invoke(app, ["signals", "missing0000"])

    assert result.exit_code == 1
    assert "Unknown stream" in result.output


def test_candidates_prints_a_ranked_table(db_path: Path) -> None:
    db.init_db(db_path)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        stream = Stream(video_id="abc12345678", title="Stream")
        session.add(stream)
        session.commit()
        session.add_all(
            [
                Candidate(
                    stream_id=stream.id, peak_t=65, start_s=40, end_s=73, total_score=0.4,
                    signal_scores={"laughter": 0.9}, raw_clip_path="clip.mp4",
                ),
                Candidate(
                    stream_id=stream.id, peak_t=125, start_s=100, end_s=133, total_score=0.8,
                    signal_scores={"loudness": 0.9}, rejection_reason="music: possible copyright claim",
                ),
            ]
        )
        session.commit()
    engine.dispose()

    result = runner.invoke(app, ["candidates", "abc12345678"])

    lines = result.output.splitlines()
    assert result.exit_code == 0
    assert "00:02:05" in lines[1] and "loudness" in lines[1] and "music" in lines[1]
    assert "00:01:05" in lines[2] and "laughter" in lines[2] and "clip ready" in lines[2]


def test_judge_prints_scores_and_cost(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db.init_db(db_path)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        session.add(Stream(video_id="abc12345678", title="Stream"))
        session.commit()
    engine.dispose()
    judged = Candidate(
        stream_id=1, peak_t=1, start_s=0, end_s=30, total_score=1, ai_score=9,
        category="rage_fail", hook="He lost it", title="GTA 6 rage",
        status=CandidateStatus.ai_passed,
    )
    report = ai_judge.JudgeReport(judged=[judged], input_tokens=100, output_tokens=20, cost_usd=0.01)
    monkeypatch.setattr(signal_store, "extract_signals", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(transcribe, "transcribe_candidates", lambda *_args: 1)
    monkeypatch.setattr(ai_judge, "has_credentials", lambda: True)
    monkeypatch.setattr(ai_judge, "judge_candidates", lambda *_args: report)

    result = runner.invoke(app, ["judge", "abc12345678"])

    assert result.exit_code == 0
    assert "rage_fail" in result.output and "He lost it" in result.output
    assert "about $0.01" in result.output


def test_judge_without_a_key_prepares_clips_for_chat(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.init_db(db_path)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        session.add(Stream(video_id="abc12345678", title="Stream"))
        session.commit()
    engine.dispose()
    monkeypatch.setattr(signal_store, "extract_signals", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(transcribe, "transcribe_candidates", lambda *_args: 0)
    monkeypatch.setattr(ai_judge, "has_credentials", lambda: False)
    monkeypatch.setattr(ai_judge, "export_for_chat_judging", lambda *_args: [Path("1"), Path("2")])

    result = runner.invoke(app, ["judge", "abc12345678"])

    assert result.exit_code == 0
    assert "ready for Claude Code to judge in chat: 2" in result.output
    assert "judge-import abc12345678" in result.output


def test_judge_import_reports_bad_decisions(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db.init_db(db_path)
    engine = db.get_engine(db_path)
    with Session(engine) as session:
        session.add(Stream(video_id="abc12345678", title="Stream"))
        session.commit()
    engine.dispose()
    monkeypatch.setattr(
        ai_judge, "import_chat_verdicts",
        lambda *_args: (ai_judge.JudgeReport(failed=1), ["Clip 3: hook is too long"]),
    )

    result = runner.invoke(app, ["judge-import", "abc12345678"])

    assert result.exit_code == 1
    assert "hook is too long" in result.output


def test_add_moment_clips_transcribes_and_queues_for_judging(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: dict[str, Any] = {}

    def fake_add(_session: Any, url: str, start_s: float, end_s: float) -> Candidate:
        received.update(url=url, start=start_s, end=end_s)
        return Candidate(id=7, stream_id=1, peak_t=0, start_s=start_s, end_s=end_s, total_score=0,
                         raw_clip_path="clip.mp4")

    monkeypatch.setattr(moments, "add_moment", fake_add)
    monkeypatch.setattr(moments, "stream_for", lambda *_args: Stream(video_id="abc12345678", title="t"))
    monkeypatch.setattr(transcribe, "transcribe_candidates", lambda *_args: 1)
    monkeypatch.setattr(ai_judge, "has_credentials", lambda: False)
    monkeypatch.setattr(ai_judge, "export_for_chat_judging", lambda *_args: [Path("7")])

    result = runner.invoke(
        app, ["add-moment", "https://youtu.be/abc12345678", "--start", "1:02:03", "--end", "1:02:30"]
    )

    assert result.exit_code == 0, result.output
    assert received == {"url": "https://youtu.be/abc12345678", "start": 3723.0, "end": 3750.0}
    assert "Clip 7 saved" in result.output
    assert "judge in chat: 1" in result.output


def test_console_can_print_emoji_after_configuration() -> None:
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252")

    configure_console(console)
    console.write("🔥")
    console.flush()

    assert raw.getvalue().decode("utf-8") == "🔥"
