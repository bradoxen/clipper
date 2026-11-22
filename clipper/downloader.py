import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlparse
from urllib.request import Request, urlopen

import yt_dlp
from sqlmodel import Session, select
from yt_dlp.utils import DownloadError, download_range_func

from clipper.config import PROJECT_ROOT
from clipper.db import Stream, Streamer

logger = logging.getLogger(__name__)

T = TypeVar("T")

DATA_DIR = PROJECT_ROOT / "data"
VODS_DIR = DATA_DIR / "vods"
CLIPS_DIR = DATA_DIR / "clips"

REQUIRED_TOOLS = ("ffmpeg", "ffprobe", "deno")
MAX_ATTEMPTS = 4
BASE_RETRY_DELAY_S = 5.0
RETRYABLE_ERRORS = (DownloadError, URLError, TimeoutError, ConnectionError)
PERMANENT_ERROR_MARKERS = (
    "private video",
    "video unavailable",
    "members-only",
    "join this channel",
    "sign in to confirm",
    "has been removed",
    "recording is not available",
    "live event will begin",
)

VIDEO_ID_PATTERN = re.compile(r"^[\w-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}
VIDEO_PATH_PREFIXES = ("live", "shorts", "embed")

AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio"
ANALYSIS_VIDEO_FORMAT = "bv*[height<=360][ext=mp4]/bv*[height<=360]/b[height<=360]"
# 1440p keeps small facecams sharp once enlarged. It is often VP9 or AV1 only, so the video
# codec is not restricted; the merge still produces an mp4.
SEGMENT_FORMAT = "bv*[height<=1440]+ba[ext=m4a]/bv*[height<=1440]+ba/b[height<=1440]"

LIVE_FORMAT = "312+234/312+233/311+234/311+233/bv*[height<=1080]+ba"
LIVE_USER_AGENT = "Mozilla/5.0"
LIVE_FETCH_TIMEOUT_S = 25

BASE_YDL_OPTIONS: dict[str, Any] = {
    "logger": logging.getLogger("yt_dlp"),
    "noprogress": True,
    "noplaylist": True,
    "retries": 10,
    "fragment_retries": 10,
    "socket_timeout": 30,
    "concurrent_fragment_downloads": 4,
}


def check_required_tools() -> None:
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing programs: {', '.join(missing)}. Install them and open a new terminal."
        )


def is_permanent_error(error: Exception) -> bool:
    if isinstance(error, HTTPError):
        return 400 <= error.code < 500 and error.code != 429
    message = str(error).casefold()
    return any(marker in message for marker in PERMANENT_ERROR_MARKERS)


def with_retries(
    action: Callable[[], T],
    description: str,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return action()
        except RETRYABLE_ERRORS as error:
            if attempt == MAX_ATTEMPTS or is_permanent_error(error):
                raise
            delay_s = BASE_RETRY_DELAY_S * 2 ** (attempt - 1)
            logger.warning(
                "%s failed (attempt %d of %d), retrying in %.0f s: %s",
                description, attempt, MAX_ATTEMPTS, delay_s, error,
            )
            sleep(delay_s)
    raise AssertionError("unreachable")


def parse_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").casefold()
    path_parts = [part for part in parsed.path.split("/") if part]
    video_id = None
    if parsed.scheme in ("http", "https"):
        if host == "youtu.be" and path_parts:
            video_id = path_parts[0]
        elif host in YOUTUBE_HOSTS and path_parts == ["watch"]:
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        elif host in YOUTUBE_HOSTS and len(path_parts) == 2:
            if path_parts[0] in VIDEO_PATH_PREFIXES:
                video_id = path_parts[1]
    if video_id is None or not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError(f"Not a YouTube video link: {url}")
    return video_id


def video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def vod_directory(video_id: str) -> Path:
    return VODS_DIR / video_id


def analysis_video_path(video_id: str) -> Path:
    return vod_directory(video_id) / "analysis.mp4"


def is_finished_livestream(info: dict[str, Any]) -> bool:
    live_status = info.get("live_status")
    if live_status is not None:
        return live_status == "was_live"
    return info.get("was_live") is True


def _output_template(directory: Path, stem: str) -> dict[str, str]:
    # A literal % in a folder name would otherwise be read as a yt-dlp field.
    escaped_path = str(directory / stem).replace("%", "%%")
    return {"default": f"{escaped_path}.%(ext)s"}


def _has_content(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _extract_info(url: str) -> dict[str, Any]:
    options = {**BASE_YDL_OPTIONS, "skip_download": True, "ignore_no_formats_error": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        return ydl.extract_info(url, download=False)


def fetch_video_info(url: str) -> dict[str, Any]:
    return with_retries(lambda: _extract_info(url), f"Reading details of {url}")


def _download(video_id: str, options: dict[str, Any], description: str) -> None:
    def run() -> None:
        with yt_dlp.YoutubeDL({**BASE_YDL_OPTIONS, **options}) as ydl:
            return_code = ydl.download([video_url(video_id)])
        if return_code:
            raise DownloadError(f"{description} ended with code {return_code}")

    with_retries(run, description)


def _set_status(
    session: Session, stream: Stream, status: str, error: str | None = None
) -> None:
    stream.status = status
    stream.error = error
    session.add(stream)
    session.commit()
    session.refresh(stream)


def run_step(
    session: Session,
    stream: Stream,
    running_status: str,
    done_status: str,
    action: Callable[[], None],
) -> None:
    _set_status(session, stream, running_status)
    try:
        action()
    except Exception as error:
        session.rollback()
        _set_status(session, stream, "failed", error=str(error))
        raise
    _set_status(session, stream, done_status)


def register_stream(session: Session, url: str) -> Stream:
    video_id = parse_video_id(url)
    existing = session.exec(select(Stream).where(Stream.video_id == video_id)).first()
    if existing is not None:
        return existing

    info = fetch_video_info(video_url(video_id))
    if not is_finished_livestream(info):
        raise ValueError(
            f"{video_id} is not a finished livestream (status: {info.get('live_status')})"
        )
    streamer = session.exec(
        select(Streamer).where(Streamer.channel_id == info.get("channel_id"))
    ).first()
    stream = Stream(
        video_id=video_id,
        title=info.get("title") or video_id,
        duration_s=info.get("duration"),
        streamer_id=streamer.id if streamer else None,
    )
    session.add(stream)
    session.commit()
    session.refresh(stream)
    return stream


def convert_to_wav(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(".tmp.wav")
    command = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(temporary),
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not convert {source}: {result.stderr[-500:]}")
    os.replace(temporary, destination)


def download_audio(stream: Stream, session: Session) -> None:
    video_id = stream.video_id
    directory = vod_directory(video_id)
    audio_path = directory / "audio.m4a"
    wav_path = directory / "audio.wav"

    def action() -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if not _has_content(audio_path):
            options = {
                "format": AUDIO_FORMAT,
                "outtmpl": _output_template(directory, "audio"),
                "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}],
            }
            _download(video_id, options, f"Audio download for {video_id}")
        if not _has_content(wav_path):
            convert_to_wav(audio_path, wav_path)
        stream.audio_path = str(audio_path)
        stream.wav_path = str(wav_path)

    run_step(session, stream, "downloading_audio", "audio_done", action)


def download_chat(stream: Stream, session: Session) -> None:
    video_id = stream.video_id
    directory = vod_directory(video_id)
    chat_path = directory / "live_chat.json"
    partial_path = directory / "live_chat.partial.live_chat.json"

    def action() -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if not _has_content(chat_path):
            options = {
                "skip_download": True,
                "writesubtitles": True,
                "subtitleslangs": ["live_chat"],
                "outtmpl": _output_template(directory, "live_chat.partial"),
            }
            _download(video_id, options, f"Chat download for {video_id}")
            if not _has_content(partial_path):
                logger.warning("No chat replay is available for %s", video_id)
                stream.chat_path = None
                return
            os.replace(partial_path, chat_path)
        stream.chat_path = str(chat_path)

    run_step(session, stream, "downloading_chat", "chat_done", action)


def _store_heatmap(stream: Stream) -> bool:
    video_id = stream.video_id
    heatmap = fetch_video_info(video_url(video_id)).get("heatmap")
    if not heatmap:
        logger.info("YouTube has no most-replayed data for %s yet", video_id)
        stream.heatmap_path = None
        return False

    directory = vod_directory(video_id)
    directory.mkdir(parents=True, exist_ok=True)
    heatmap_path = directory / "heatmap.json"
    temporary = directory / "heatmap.tmp.json"
    temporary.write_text(json.dumps(heatmap), encoding="utf-8")
    os.replace(temporary, heatmap_path)
    stream.heatmap_path = str(heatmap_path)
    return True


def fetch_heatmap(stream: Stream, session: Session) -> None:
    def action() -> None:
        if not stream.heatmap_path:
            _store_heatmap(stream)

    run_step(session, stream, "fetching_heatmap", "heatmap_done", action)


def refetch_heatmap(stream: Stream, session: Session) -> bool:
    found = _store_heatmap(stream)
    session.add(stream)
    session.commit()
    session.refresh(stream)
    return found


def download_analysis_video(stream: Stream, session: Session) -> None:
    video_id = stream.video_id
    directory = vod_directory(video_id)

    def action() -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if _has_content(analysis_video_path(video_id)):
            return
        options = {
            "format": ANALYSIS_VIDEO_FORMAT,
            "outtmpl": _output_template(directory, "analysis"),
            "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        }
        _download(video_id, options, f"Analysis video download for {video_id}")

    run_step(session, stream, "downloading_analysis_video", "downloaded", action)


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}".rstrip("0").rstrip(".")


def download_segment(stream: Stream, start_s: float, end_s: float) -> Path:
    if start_s < 0 or end_s <= start_s:
        raise ValueError(f"Invalid time range: {start_s} to {end_s}")

    video_id = stream.video_id
    directory = CLIPS_DIR / video_id
    stem = f"{_format_seconds(start_s)}_{_format_seconds(end_s)}"
    segment_path = directory / f"{stem}.mp4"
    if _has_content(segment_path):
        return segment_path

    directory.mkdir(parents=True, exist_ok=True)
    # Audio is kept because Phase 4 transcribes these clip files.
    options = {
        "format": SEGMENT_FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": _output_template(directory, stem),
        "download_ranges": download_range_func(None, [(start_s, end_s)]),
        "force_keyframes_at_cuts": True,
        # ffmpeg's normal output is huge and prints signed download links.
        "external_downloader_args": {"ffmpeg_i": ["-hide_banner", "-loglevel", "fatal", "-nostats"]},
    }
    _download(video_id, options, f"Segment {stem} of {video_id}")
    if not _has_content(segment_path):
        raise RuntimeError(f"Segment was not created: {segment_path}")
    return segment_path


def apply_download_settings(cookies_from_browser: str | None, cookies_file: str | None = None) -> None:
    """Let yt-dlp reuse a YouTube login when YouTube asks to prove you are not a bot.

    A saved cookies file is preferred: Chromium browsers lock their own login data while open.
    """
    BASE_YDL_OPTIONS.pop("cookiesfrombrowser", None)
    BASE_YDL_OPTIONS.pop("cookiefile", None)
    if cookies_file:
        path = Path(cookies_file)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            raise ValueError(f"Cookies file not found: {path}")
        BASE_YDL_OPTIONS["cookiefile"] = str(path)
    elif cookies_from_browser:
        BASE_YDL_OPTIONS["cookiesfrombrowser"] = (cookies_from_browser,)


def parse_media_playlist(text: str, base_url: str) -> dict[int, tuple[float, str]]:
    """Map each live HLS piece's sequence number to its length and address."""
    sequence, duration, pieces = 0, 0.0, {}
    if "#EXT-X-MAP" in text:
        raise RuntimeError("This live stream uses a piece format that cannot be joined directly")
    for line in text.splitlines():
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            sequence = int(line.split(":", 1)[1])
        elif line.startswith("#EXTINF:"):
            duration = float(line.split(":", 1)[1].split(",")[0])
        elif line and not line.startswith("#"):
            pieces[sequence] = (duration, urljoin(base_url, line))
            sequence += 1
    return pieces


def choose_live_pieces(
    video_pieces: dict[int, tuple[float, str]], audio_pieces: dict[int, tuple[float, str]],
    seconds_ago: float, length_s: float,
) -> list[int]:
    """Pick matching video and audio pieces for a window that ended `seconds_ago` before now."""
    shared = sorted(set(video_pieces) & set(audio_pieces))[:-1]
    chosen: list[int] = []
    skipped = 0.0
    collected = 0.0
    for sequence in reversed(shared):
        duration = video_pieces[sequence][0]
        if skipped < seconds_ago:
            skipped += duration
            continue
        chosen.insert(0, sequence)
        collected += duration
        if collected >= length_s:
            break
    return chosen


def _fetch_bytes(url: str) -> bytes:
    def read() -> bytes:
        request = Request(url, headers={"User-Agent": LIVE_USER_AGENT})
        with urlopen(request, timeout=LIVE_FETCH_TIMEOUT_S) as response:
            return response.read()

    return with_retries(read, "Fetching a live stream piece")


def download_live_window(video_id: str, seconds_ago: float, length_s: float) -> Path:
    """Save part of a stream that is still live, using YouTube's rewind buffer."""
    options = {**BASE_YDL_OPTIONS, "skip_download": True, "format": LIVE_FORMAT}
    info = with_retries(
        lambda: yt_dlp.YoutubeDL(options).extract_info(video_url(video_id), download=False),
        f"Reading live stream {video_id}",
    )
    if info.get("live_status") != "is_live":
        raise ValueError(f"{video_id} is not live right now; use the process command instead")
    video_format, audio_format = info["requested_formats"]
    video_pieces = parse_media_playlist(_fetch_bytes(video_format["url"]).decode("utf-8"), video_format["url"])
    audio_pieces = parse_media_playlist(_fetch_bytes(audio_format["url"]).decode("utf-8"), audio_format["url"])
    chosen = choose_live_pieces(video_pieces, audio_pieces, seconds_ago, length_s)
    if not chosen:
        raise ValueError("That moment is older than YouTube's rewind buffer for this stream")

    directory = CLIPS_DIR / video_id
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    output = directory / f"live_{stamp}.mp4"
    with tempfile.TemporaryDirectory() as folder:
        joined = {}
        for name, pieces in (("video", video_pieces), ("audio", audio_pieces)):
            joined[name] = Path(folder) / f"{name}.ts"
            with joined[name].open("wb") as handle:
                for sequence in chosen:
                    handle.write(_fetch_bytes(pieces[sequence][1]))
        command = [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(joined["video"]), "-i", str(joined["audio"]),
            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"Could not join the live pieces: {result.stderr[-300:]}")
    return output


def process_stream(session: Session, url: str) -> Stream:
    stream = register_stream(session, url)
    download_audio(stream, session)
    download_chat(stream, session)
    fetch_heatmap(stream, session)
    download_analysis_video(stream, session)
    return stream
