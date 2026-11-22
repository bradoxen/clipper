import json
import shutil
import subprocess
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session
from yt_dlp.utils import DownloadError

from clipper import downloader
from clipper.db import Stream, Streamer, get_engine, init_db

VIDEO_ID = "qSIneKLr0ZI"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
CHANNEL_ID = "UCPLACEHOLDER00000000001"


class FakeYoutubeDL:
    info: dict[str, Any] = {}
    created_options: list[dict[str, Any]] = []
    on_download: Callable[[dict[str, Any]], None] = staticmethod(lambda options: None)

    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options
        FakeYoutubeDL.created_options.append(options)

    def __enter__(self) -> "FakeYoutubeDL":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
        assert download is False
        return FakeYoutubeDL.info

    def download(self, urls: list[str]) -> int:
        FakeYoutubeDL.on_download(self.options)
        return 0


def output_file(options: dict[str, Any], extension: str) -> Path:
    template = options["outtmpl"]["default"].replace("%%", "%")
    return Path(template.replace("%(ext)s", extension))


@pytest.fixture(autouse=True)
def isolated_downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeYoutubeDL.info = {
        "live_status": "was_live", "title": "Chained Together", "duration": 3480.0,
        "channel_id": CHANNEL_ID,
    }
    FakeYoutubeDL.created_options = []
    FakeYoutubeDL.on_download = staticmethod(lambda options: None)
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
    monkeypatch.setattr(downloader, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)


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
    saved = Stream(video_id=VIDEO_ID, title="Chained Together", duration_s=3480.0)
    session.add(saved)
    session.commit()
    session.refresh(saved)
    return saved


@pytest.mark.parametrize(
    "url",
    [
        VIDEO_URL,
        f"https://youtube.com/watch?t=5&v={VIDEO_ID}",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?si=abc",
        f"https://www.youtube.com/live/{VIDEO_ID}",
    ],
)
def test_parse_video_id_accepts_youtube_links(url: str) -> None:
    assert downloader.parse_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "not a link",
        f"https://example.com/watch?v={VIDEO_ID}",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=../../evil1",
        "https://www.youtube.com/@channel/streams",
    ],
)
def test_parse_video_id_rejects_other_input(url: str) -> None:
    with pytest.raises(ValueError):
        downloader.parse_video_id(url)


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({"live_status": "was_live"}, True),
        ({"live_status": "is_live", "was_live": True}, False),
        ({"live_status": "not_live"}, False),
        ({"was_live": True}, True),
        ({}, False),
    ],
)
def test_is_finished_livestream(info: dict[str, Any], expected: bool) -> None:
    assert downloader.is_finished_livestream(info) is expected


def test_retries_network_errors_with_growing_delay() -> None:
    delays: list[float] = []
    attempts: list[int] = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise DownloadError("Connection reset")
        return "done"

    assert downloader.with_retries(flaky, "test", sleep=delays.append) == "done"
    assert delays == [5.0, 10.0]


def test_gives_up_after_the_last_attempt() -> None:
    attempts: list[int] = []

    def always_fails() -> None:
        attempts.append(1)
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        downloader.with_retries(always_fails, "test", sleep=lambda _: None)
    assert len(attempts) == downloader.MAX_ATTEMPTS


@pytest.mark.parametrize(
    "error",
    [
        DownloadError("ERROR: Private video"),
        DownloadError("ERROR: Sign in to confirm you're not a bot"),
        HTTPError("https://example.com", 404, "Not Found", None, None),
    ],
)
def test_permanent_errors_are_not_retried(error: Exception) -> None:
    attempts: list[int] = []

    def fails() -> None:
        attempts.append(1)
        raise error

    with pytest.raises(type(error)):
        downloader.with_retries(fails, "test", sleep=lambda _: None)
    assert len(attempts) == 1


def test_rate_limit_is_retried() -> None:
    error = HTTPError("https://example.com", 429, "Too Many Requests", None, None)

    assert downloader.is_permanent_error(error) is False


def test_register_stream_saves_details_and_links_streamer(session: Session) -> None:
    streamer = Streamer(name="Someone", channel_id=CHANNEL_ID, handle="someone")
    session.add(streamer)
    session.commit()

    stream = downloader.register_stream(session, VIDEO_URL)

    assert stream.status == "queued"
    assert stream.title == "Chained Together"
    assert stream.duration_s == 3480.0
    assert stream.streamer_id == streamer.id


def test_register_stream_reuses_existing_row(session: Session, stream: Stream) -> None:
    assert downloader.register_stream(session, VIDEO_URL).id == stream.id
    assert FakeYoutubeDL.created_options == []


def test_register_stream_refuses_a_stream_still_live(session: Session) -> None:
    FakeYoutubeDL.info = {"live_status": "is_live"}

    with pytest.raises(ValueError, match="is_live"):
        downloader.register_stream(session, VIDEO_URL)


def test_download_audio_saves_both_files(
    session: Session, stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_convert(source: Path, destination: Path) -> None:
        assert source.read_bytes() == b"audio"
        destination.write_bytes(b"wav")

    FakeYoutubeDL.on_download = staticmethod(
        lambda options: output_file(options, "m4a").write_bytes(b"audio")
    )
    monkeypatch.setattr(downloader, "convert_to_wav", fake_convert)

    downloader.download_audio(stream, session)

    assert stream.status == "audio_done"
    assert Path(stream.audio_path).name == "audio.m4a"
    assert Path(stream.wav_path).read_bytes() == b"wav"
    assert FakeYoutubeDL.created_options[0]["format"] == downloader.AUDIO_FORMAT


def test_finished_audio_is_not_downloaded_again(
    session: Session, stream: Stream, tmp_path: Path
) -> None:
    directory = tmp_path / "vods" / VIDEO_ID
    directory.mkdir(parents=True)
    (directory / "audio.m4a").write_bytes(b"audio")
    (directory / "audio.wav").write_bytes(b"wav")

    downloader.download_audio(stream, session)

    assert FakeYoutubeDL.created_options == []
    assert stream.status == "audio_done"


def test_failed_step_records_the_error(session: Session, stream: Stream) -> None:
    def fail(_: dict[str, Any]) -> None:
        raise DownloadError("ERROR: Private video")

    FakeYoutubeDL.on_download = staticmethod(fail)

    with pytest.raises(DownloadError):
        downloader.download_audio(stream, session)

    assert stream.status == "failed"
    assert "Private video" in stream.error


def test_download_chat_saves_the_replay(session: Session, stream: Stream) -> None:
    FakeYoutubeDL.on_download = staticmethod(
        lambda options: output_file(options, "live_chat.json").write_text("{}\n", encoding="utf-8")
    )

    downloader.download_chat(stream, session)

    options = FakeYoutubeDL.created_options[0]
    assert options["skip_download"] is True
    assert options["subtitleslangs"] == ["live_chat"]
    assert Path(stream.chat_path).name == "live_chat.json"
    assert Path(stream.chat_path).is_file()
    assert stream.status == "chat_done"


def test_missing_chat_replay_is_not_a_failure(session: Session, stream: Stream) -> None:
    downloader.download_chat(stream, session)

    assert stream.chat_path is None
    assert stream.status == "chat_done"


def test_fetch_heatmap_writes_points(session: Session, stream: Stream) -> None:
    points = [{"start_time": 0.0, "end_time": 10.0, "value": 0.5}]
    FakeYoutubeDL.info = {"heatmap": points}

    downloader.fetch_heatmap(stream, session)

    assert json.loads(Path(stream.heatmap_path).read_text(encoding="utf-8")) == points
    assert stream.status == "heatmap_done"


def test_missing_heatmap_can_be_fetched_later(session: Session, stream: Stream) -> None:
    FakeYoutubeDL.info = {}
    downloader.fetch_heatmap(stream, session)
    assert stream.heatmap_path is None
    assert downloader.refetch_heatmap(stream, session) is False

    FakeYoutubeDL.info = {"heatmap": [{"start_time": 0, "end_time": 1, "value": 1}]}

    assert downloader.refetch_heatmap(stream, session) is True
    assert Path(stream.heatmap_path).is_file()


def test_analysis_video_is_limited_to_360p(session: Session, stream: Stream) -> None:
    FakeYoutubeDL.on_download = staticmethod(
        lambda options: output_file(options, "mp4").write_bytes(b"video")
    )

    downloader.download_analysis_video(stream, session)

    assert "height<=360" in FakeYoutubeDL.created_options[0]["format"]
    assert downloader.analysis_video_path(VIDEO_ID).is_file()
    assert stream.status == "downloaded"


def test_segment_downloads_only_the_requested_range(stream: Stream) -> None:
    FakeYoutubeDL.on_download = staticmethod(
        lambda options: output_file(options, "mp4").write_bytes(b"clip")
    )

    path = downloader.download_segment(stream, 95, 133.5)

    options = FakeYoutubeDL.created_options[0]
    assert path.name == "95_133.5.mp4"
    assert path.parent.name == VIDEO_ID
    assert options["download_ranges"].ranges == [(95, 133.5)]
    assert options["force_keyframes_at_cuts"] is True
    assert "height<=1440" in options["format"]
    assert options["merge_output_format"] == "mp4"
    assert "-nostats" in options["external_downloader_args"]["ffmpeg_i"]


@pytest.mark.parametrize(("start_s", "end_s"), [(-1, 10), (10, 10), (20, 10)])
def test_segment_rejects_invalid_ranges(stream: Stream, start_s: float, end_s: float) -> None:
    with pytest.raises(ValueError):
        downloader.download_segment(stream, start_s, end_s)


def test_output_template_escapes_percent_signs(tmp_path: Path) -> None:
    template = downloader._output_template(tmp_path / "100% done", "audio")["default"]

    assert "100%% done" in template
    assert template.endswith("audio.%(ext)s")


def test_process_stream_runs_every_step_in_order(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download(options: dict[str, Any]) -> None:
        if options.get("writesubtitles"):
            extension = "live_chat.json"
        elif options["format"] == downloader.ANALYSIS_VIDEO_FORMAT:
            extension = "mp4"
        else:
            extension = "m4a"
        output_file(options, extension).write_bytes(b"data")

    FakeYoutubeDL.on_download = staticmethod(fake_download)
    monkeypatch.setattr(
        downloader, "convert_to_wav", lambda _source, target: target.write_bytes(b"wav")
    )

    stream = downloader.process_stream(session, VIDEO_URL)

    assert stream.status == "downloaded"
    assert stream.error is None
    assert stream.audio_path and stream.wav_path and stream.chat_path


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_convert_to_wav_makes_16khz_mono(tmp_path: Path) -> None:
    source = tmp_path / "folder with spaces" / "tone.m4a"
    source.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1:sample_rate=44100", "-ac", "2", str(source)],
        check=True,
    )
    destination = source.with_name("tone.wav")

    downloader.convert_to_wav(source, destination)

    with wave.open(str(destination), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2


def test_convert_to_wav_reports_bad_input(tmp_path: Path) -> None:
    source = tmp_path / "broken.m4a"
    source.write_bytes(b"not audio")

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    with pytest.raises(RuntimeError, match="could not convert"):
        downloader.convert_to_wav(source, tmp_path / "out.wav")
    assert not (tmp_path / "out.tmp.wav").exists()


LIVE_PLAYLIST = """#EXTM3U
#EXT-X-MEDIA-SEQUENCE:100
#EXTINF:5.0,
sq/100/piece.ts
#EXTINF:5.0,
sq/101/piece.ts
#EXTINF:5.0,
sq/102/piece.ts
#EXTINF:5.0,
sq/103/piece.ts
#EXTINF:5.0,
sq/104/piece.ts
"""


def test_live_playlist_is_read_into_numbered_pieces() -> None:
    pieces = downloader.parse_media_playlist(LIVE_PLAYLIST, "https://host/live/index.m3u8")

    assert sorted(pieces) == [100, 101, 102, 103, 104]
    assert pieces[102] == (5.0, "https://host/live/sq/102/piece.ts")


def test_unsupported_live_piece_format_is_reported() -> None:
    with pytest.raises(RuntimeError):
        downloader.parse_media_playlist("#EXTM3U\n#EXT-X-MAP:URI=init.mp4\n", "https://host/")


def test_live_window_skips_back_and_keeps_pieces_in_order() -> None:
    pieces = downloader.parse_media_playlist(LIVE_PLAYLIST, "https://host/")

    assert downloader.choose_live_pieces(pieces, pieces, 0, 10) == [102, 103]
    assert downloader.choose_live_pieces(pieces, pieces, 5, 10) == [101, 102]
    assert downloader.choose_live_pieces(pieces, pieces, 60, 10) == []


def test_browser_login_setting_is_passed_to_ytdlp() -> None:
    downloader.apply_download_settings("chrome")
    assert downloader.BASE_YDL_OPTIONS["cookiesfrombrowser"] == ("chrome",)

    downloader.apply_download_settings(None)
    assert "cookiesfrombrowser" not in downloader.BASE_YDL_OPTIONS


def test_saved_cookies_file_is_preferred(tmp_path: Path) -> None:
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    downloader.apply_download_settings("opera", str(cookies))

    assert downloader.BASE_YDL_OPTIONS["cookiefile"] == str(cookies)
    assert "cookiesfrombrowser" not in downloader.BASE_YDL_OPTIONS
    downloader.apply_download_settings(None)
    assert "cookiefile" not in downloader.BASE_YDL_OPTIONS


def test_missing_cookies_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cookies file not found"):
        downloader.apply_download_settings(None, str(tmp_path / "missing.txt"))


def test_missing_programs_are_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloader.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="ffmpeg, ffprobe, deno"):
        downloader.check_required_tools()
