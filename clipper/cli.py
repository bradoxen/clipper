import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, TextIO
from urllib.error import URLError
from zoneinfo import ZoneInfo

import typer
from sqlmodel import Session, select
from yt_dlp.utils import DownloadError

from clipper import (
    ai_judge, analytics, db, detector, downloader, moments, pipeline, postiz, scheduler, transcribe,
    uploader, watcher,
)
from clipper.config import ConfigError, load_settings, load_streamers
from clipper.editor import render
from clipper.signals import store as signal_store

STUB_COMMANDS: tuple[str, ...] = ()
USER_FACING_ERRORS = (ConfigError, ValueError, RuntimeError, DownloadError, URLError)

app = typer.Typer(no_args_is_help=True, add_completion=False)


def configure_console(*streams: TextIO) -> None:
    # Stream titles contain emoji, which crash the default Windows console encoding.
    for stream in streams:
        stream.reconfigure(encoding="utf-8", errors="replace")


def configure_runtime() -> None:
    configure_console(sys.stdout, sys.stderr)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("yt_dlp").setLevel(logging.WARNING)


def _exit_with_error(error: Exception) -> typer.Exit:
    typer.echo(f"Error: {error}", err=True)
    return typer.Exit(code=1)


def _describe_file(label: str, path: Path | None) -> str:
    if path is None or not path.is_file():
        return f"{label}: none"
    return f"{label}: {path} ({path.stat().st_size / 1_000_000:.1f} MB)"


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


@app.command("init-db")
def init_db_command() -> None:
    """Create the database and its tables."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    typer.echo(f"Database ready: {db_path}")


def _load_settings() -> Any:
    settings = load_settings()
    downloader.apply_download_settings(
        settings.downloads.cookies_from_browser, settings.downloads.cookies_file
    )
    return settings


@app.command("grab-live")
def grab_live_command(
    youtube_url: str = typer.Argument(..., help="Link to a stream that is live right now."),
    minutes_ago: float = typer.Option(0.0, "--minutes-ago", min=0, help="How long ago the moment ended."),
    length: float = typer.Option(60.0, "--length", min=5, max=600, help="Seconds to save."),
) -> None:
    """Save a moment from a stream that is still live, using YouTube's rewind buffer."""
    try:
        downloader.check_required_tools()
        _load_settings()
        video_id = downloader.parse_video_id(youtube_url)
        path = downloader.download_live_window(video_id, minutes_ago * 60, length)
        typer.echo(f"Saved: {path}")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error


@app.command("postiz-channels")
def postiz_channels_command() -> None:
    """List the accounts connected in Postiz, with the ids to put in settings.yaml."""
    try:
        settings = _load_settings()
        for channel in postiz.list_channels(settings.postiz):
            typer.echo(f"{channel.get('id')}  {channel.get('identifier') or channel.get('providerIdentifier')}  {channel.get('name')}")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error


def _run_watch_pass(engine: Any) -> None:
    settings = _load_settings()
    streamers = load_streamers()
    with Session(engine) as session:
        queued = watcher.watch_once(session, settings, streamers)
        typer.echo(f"New streams queued: {len(queued)}")
        for stream in queued:
            typer.echo(f"  {stream.video_id}  {stream.title}")


@app.command("watch")
def watch_command(
    loop: bool = typer.Option(False, "--loop", help="Keep checking until stopped."),
    interval: int = typer.Option(600, "--interval", min=60, help="Seconds between checks."),
) -> None:
    """Check approved channels for finished GTA 6 livestreams."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        if loop:
            watcher.watch_loop(lambda: _run_watch_pass(engine), interval)
        else:
            _run_watch_pass(engine)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


def _find_stream(session: Session, video_id: str) -> db.Stream:
    stream = session.exec(select(db.Stream).where(db.Stream.video_id == video_id)).first()
    if stream is None:
        raise ValueError(f"Unknown stream {video_id}. Run the process command first.")
    return stream


@app.command("process")
def process_command(youtube_url: str = typer.Argument(..., help="Finished livestream link.")) -> None:
    """Download a finished livestream, find its best moments and cut them into clips."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        settings = _load_settings()
        with Session(engine) as session:
            watcher.sync_streamers(session, load_streamers())
            stream = downloader.process_stream(session, youtube_url)
            signals = signal_store.extract_signals(stream, session, settings)
            candidates = detector.detect_candidates(stream, session, settings, signals)
            failed_clips = detector.cut_candidate_clips(stream, session)
            transcribe.transcribe_candidates(stream, session, settings)
            typer.echo(f"Stream: {stream.title}")
            typer.echo(f"Moments found: {len(candidates)}, clips that failed: {failed_clips}")
            _run_judge(stream, session, settings, signals)
            typer.echo(f"Status: {stream.status}")
            typer.echo(_describe_file("Audio", _optional_path(stream.audio_path)))
            typer.echo(_describe_file("WAV", _optional_path(stream.wav_path)))
            typer.echo(_describe_file("Chat", _optional_path(stream.chat_path)))
            typer.echo(_describe_file("Heatmap", _optional_path(stream.heatmap_path)))
            typer.echo(
                _describe_file("Analysis video", downloader.analysis_video_path(stream.video_id))
            )
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("signals")
def signals_command(
    video_id: str = typer.Argument(..., help="YouTube video id of a downloaded stream."),
    force: bool = typer.Option(False, "--force", help="Recalculate even if saved results exist."),
) -> None:
    """Measure each second of a stream and print its strongest moments."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    started = time.perf_counter()
    try:
        downloader.check_required_tools()
        settings = _load_settings()
        with Session(engine) as session:
            stream = _find_stream(session, video_id)
            signals = signal_store.extract_signals(stream, session, settings, force=force)
        for name, values in signals.items():
            moments = signal_store.top_moments(values)
            summary = "  ".join(
                f"{signal_store.format_timestamp(second)} ({score:.2f})" for second, score in moments
            )
            typer.echo(f"{name}: {summary or 'no signal'}")
        typer.echo(f"Finished in {time.perf_counter() - started:.1f} s")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("candidates")
def candidates_command(
    video_id: str = typer.Argument(..., help="YouTube video id of a processed stream."),
) -> None:
    """Show the moments picked from a stream."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        settings = _load_settings()
        with Session(engine) as session:
            stream = _find_stream(session, video_id)
            typer.echo(f"{'Rank':<5}{'Time':<10}{'Score':<7}{'Top signal':<18}Status")
            for rank, row in enumerate(detector.stream_candidates(stream, session), start=1):
                timestamp = signal_store.format_timestamp(int(row.peak_t))
                top_signal = detector.top_contributing_signal(row, settings)
                state = row.rejection_reason or ("clip ready" if row.raw_clip_path else "no clip yet")
                typer.echo(f"{rank:<5}{timestamp:<10}{row.total_score:<7.2f}{top_signal:<18}{state}")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


def _print_judge_report(report: ai_judge.JudgeReport) -> None:
    typer.echo(f"{'Score':<7}{'Result':<13}{'Category':<18}{'Hook':<40}Title")
    for row in sorted(report.judged, key=lambda item: -(item.ai_score or 0)):
        score = row.ai_score if row.ai_score is not None else "-"
        typer.echo(f"{score!s:<7}{row.status.value:<13}{row.category or '-':<18}{row.hook or '-':<40}{row.title or '-'}")
    typer.echo(
        f"Judged: {len(report.judged)}, failed: {report.failed}, tokens: "
        f"{report.input_tokens} in / {report.output_tokens} out, about ${report.cost_usd:.2f}"
    )


def _run_judge(stream: db.Stream, session: Session, settings: Any, signals: Any) -> None:
    if ai_judge.has_credentials():
        _print_judge_report(ai_judge.judge_candidates(stream, session, settings, signals))
        return
    folders = ai_judge.export_for_chat_judging(stream, session, settings, signals)
    typer.echo(f"No API key set. Clips ready for Claude Code to judge in chat: {len(folders)}")
    typer.echo(f"Folder: {ai_judge.JUDGE_QUEUE_DIR / stream.video_id}")
    typer.echo(f"After judging, run: python -m clipper judge-import {stream.video_id}")


@app.command("judge-import")
def judge_import_command(
    video_id: str = typer.Argument(..., help="YouTube video id of a processed stream."),
) -> None:
    """Save the decisions Claude Code wrote while judging clips in chat."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        settings = _load_settings()
        with Session(engine) as session:
            stream = _find_stream(session, video_id)
            report, problems = ai_judge.import_chat_verdicts(stream, session, settings)
            _print_judge_report(report)
            for problem in problems:
                typer.echo(f"Problem: {problem}", err=True)
            if problems:
                raise typer.Exit(code=1)
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("add-moment")
def add_moment_command(
    youtube_url: str = typer.Argument(..., help="Finished livestream link."),
    start: str = typer.Option(..., "--start", help="Start time: seconds, MM:SS or HH:MM:SS."),
    end: str = typer.Option(..., "--end", help="End time: seconds, MM:SS or HH:MM:SS."),
) -> None:
    """Clip one known moment without downloading or scoring the whole stream."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        settings = _load_settings()
        start_s, end_s = moments.parse_timestamp(start), moments.parse_timestamp(end)
        with Session(engine) as session:
            watcher.sync_streamers(session, load_streamers())
            candidate = moments.add_moment(session, youtube_url, start_s, end_s)
            stream = moments.stream_for(session, candidate)
            typer.echo(f"Clip {candidate.id} saved: {candidate.raw_clip_path}")
            transcribe.transcribe_candidates(stream, session, settings)
            _run_judge(stream, session, settings, {})
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("judge")
def judge_command(
    video_id: str = typer.Argument(..., help="YouTube video id of a processed stream."),
) -> None:
    """Transcribe a stream's clips and have Claude score them."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        settings = _load_settings()
        with Session(engine) as session:
            stream = _find_stream(session, video_id)
            signals = signal_store.extract_signals(stream, session, settings)
            transcribed = transcribe.transcribe_candidates(stream, session, settings)
            typer.echo(f"Clips transcribed: {transcribed}")
            _run_judge(stream, session, settings, signals)
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("render")
def render_command(candidate_id: int = typer.Argument(..., help="Clip number.")) -> None:
    """Render one approved-by-AI clip as a vertical video."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        with Session(engine) as session:
            candidate = session.get(db.Candidate, candidate_id)
            if candidate is None:
                raise ValueError(f"Unknown clip {candidate_id}")
            stream = session.get(db.Stream, candidate.stream_id)
            typer.echo(f"Rendered: {render.render_final(candidate, stream, session)}")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("render-all")
def render_all_command(
    video_id: str = typer.Argument(..., help="YouTube video id of a processed stream."),
) -> None:
    """Render every clip from a stream that passed the AI judge."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        downloader.check_required_tools()
        with Session(engine) as session:
            stream = _find_stream(session, video_id)
            rendered, failures = render.render_stream(stream, session)
            for path in rendered:
                typer.echo(f"Rendered: {path}")
            typer.echo(f"Finished: {len(rendered)} rendered, {failures} failed")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


def _print_schedule(session: Session, settings: Any, new_ids: set[int]) -> None:
    zone = ZoneInfo(settings.upload.timezone)
    rows = session.exec(
        select(db.Upload).where(db.Upload.status == "scheduled").order_by(db.Upload.publish_at)
    ).all()
    typer.echo(f"{'Clip':<6}{settings.upload.timezone + ' time':<24}{'UTC':<19}Title")
    for row in rows:
        candidate = session.get(db.Candidate, row.candidate_id)
        marker = " (new)" if row.id in new_ids else ""
        local_time = f"{row.publish_at.astimezone(zone):%Y-%m-%d %H:%M}"
        typer.echo(f"{row.candidate_id:<6}{local_time:<24}{row.publish_at:%Y-%m-%d %H:%M}  {candidate.title or '-'}{marker}")


@app.command("schedule")
def schedule_command() -> None:
    """Give approved clips upload times. Nothing is uploaded here."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        settings = _load_settings()
        with Session(engine) as session:
            watcher.sync_streamers(session, load_streamers())
            new_rows = scheduler.assign_slots(session, settings)
            typer.echo(f"Newly scheduled: {len(new_rows)}")
            _print_schedule(session, settings, {row.id for row in new_rows})
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("upload-due")
def upload_due_command(
    live: bool = typer.Option(False, "--live", help="Really upload. Without it, only show what would be sent."),
) -> None:
    """Upload scheduled clips that publish within 24 hours (dry run unless --live)."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        settings = _load_settings()
        with Session(engine) as session:
            watcher.sync_streamers(session, load_streamers())
            if not live:
                typer.echo("Dry run: nothing is uploaded. Pass --live to upload.")
            rows = scheduler.upload_due(session, settings, live=live)
            for row in rows:
                candidate = session.get(db.Candidate, row.candidate_id)
                if live:
                    typer.echo(f"Uploaded clip {row.candidate_id}: https://youtube.com/shorts/{row.yt_video_id}")
                    continue
                plan = uploader.upload(session, candidate, row.publish_at, live=False)
                typer.echo(f"Clip {row.candidate_id} would upload {plan.video_path} with:")
                typer.echo(json.dumps(plan.request_body, ensure_ascii=False, indent=2))
            typer.echo(f"{'Uploaded' if live else 'Would upload'}: {len(rows)}")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


@app.command("serve")
def serve_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on."),
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Port to listen on."),
) -> None:
    """Run the review API that the dashboard talks to."""
    import uvicorn

    from clipper import api

    try:
        review_app = api.create_app(db.DEFAULT_DB_PATH)
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    uvicorn.run(review_app, host=host, port=port)


@app.command("analytics")
def analytics_command(
    apply: bool = typer.Option(False, "--apply", help="Save the proposed signal weights to settings.yaml."),
) -> None:
    """Fetch view numbers, show what performs best and propose new signal weights."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    try:
        settings = _load_settings()
        with Session(engine) as session:
            try:
                typer.echo(f"Metrics fetched: {analytics.fetch_metrics(session, settings)}")
            except (analytics.AnalyticsError, uploader.UploaderError) as error:
                typer.echo(f"Metrics not fetched: {error}", err=True)
            typer.echo(analytics.format_report(analytics.report(session)))
            suggestion = analytics.suggest_weights(session, settings, apply=apply)
            typer.echo(analytics.format_suggestion(suggestion))
    except (*USER_FACING_ERRORS, analytics.AnalyticsError) as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


def _run_one_cycle(engine: Any, live: bool) -> None:
    settings = _load_settings()
    streamers = load_streamers()
    with Session(engine) as session:
        summary = pipeline.run_cycle(session, settings, streamers, live=live)
    typer.echo(pipeline.format_summary(summary, settings.keep_days))


@app.command("run")
def run_command(
    loop: bool = typer.Option(False, "--loop", help="Run a cycle every --interval seconds until stopped."),
    interval: int = typer.Option(pipeline.LOOP_INTERVAL_S, "--interval", min=60, help="Seconds between cycles."),
    live: bool = typer.Option(False, "--live", help="Really upload, but only if auto_upload is true in settings.yaml."),
) -> None:
    """Run the whole pipeline hands-free: find, process, render, schedule, upload, measure."""
    db_path = db.init_db(db.DEFAULT_DB_PATH)
    engine = db.get_engine(db_path)
    log_path = pipeline.configure_cycle_logging()
    typer.echo(f"Log file: {log_path}")
    try:
        downloader.check_required_tools()
        if loop:
            watcher.watch_loop(lambda: _run_one_cycle(engine, live), interval)
        else:
            _run_one_cycle(engine, live)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    except USER_FACING_ERRORS as error:
        raise _exit_with_error(error) from error
    finally:
        engine.dispose()


def _not_implemented() -> None:
    """Not implemented yet."""
    typer.echo("not implemented")


for command_name in STUB_COMMANDS:
    app.command(command_name)(_not_implemented)
