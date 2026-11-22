from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from clipper import watcher
from clipper.config import Settings, StreamerConfig, load_settings
from clipper.db import Stream, Streamer, get_engine, init_db

FEED_XML = (Path(__file__).parent / "fixtures" / "channel_feed.xml").read_text(encoding="utf-8")
ENABLED_CHANNEL = "UCPLACEHOLDER00000000001"
DISABLED_CHANNEL = "UCPLACEHOLDER00000000002"
LIVE_STATUS_BY_VIDEO = {
    "finishedGta": "was_live",
    "stillLiveGt": "is_live",
    "uploadedGta": "not_live",
}


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


@pytest.fixture
def settings() -> Settings:
    return load_settings()


def streamer_config(channel_id: str = ENABLED_CHANNEL, allows_clipping: bool = True) -> StreamerConfig:
    return StreamerConfig(
        name=f"Streamer {channel_id[-1]}",
        channel_id=channel_id,
        handle=f"streamer{channel_id[-1]}",
        allows_clipping=allows_clipping,
    )


def fake_info(url: str) -> dict[str, Any]:
    video_id = url.rsplit("=", 1)[1]
    return {"live_status": LIVE_STATUS_BY_VIDEO[video_id], "duration": 3600}


def test_parse_feed_reads_every_entry() -> None:
    entries = watcher.parse_feed(FEED_XML)

    assert [entry.video_id for entry in entries] == [
        "finishedGta", "stillLiveGt", "uploadedGta", "minecraft00",
    ]
    assert entries[0].title == "Playing GTA 6 for the First Time 🔥"
    assert entries[2].title == "Exploring Vice City & Leonida"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Playing GTA 6 today", True),
        ("playing gta 6 today", True),
        ("GTA  6 with extra space", True),
        ("gta6 marathon", True),
        ("GTA VI first look", True),
        ("Driving through VICE CITY", True),
        ("Welcome to Leonida!", True),
        ("GTA 60 fps test", False),
        ("GTA VII rumours", False),
        ("Vice City Stories? No: Vice Cityscape", True),
        ("Vice Cityscape only", False),
        ("Minecraft Survival", False),
    ],
)
def test_title_matching(settings: Settings, title: str, expected: bool) -> None:
    assert watcher.title_matches(title, settings.title_keywords) is expected


def test_watch_queues_only_finished_matching_streams(engine: Engine, settings: Settings) -> None:
    with Session(engine) as session:
        queued = watcher.watch_once(
            session, settings, [streamer_config()],
            fetch_channel_feed=lambda _: FEED_XML, fetch_info=fake_info,
        )

        assert [stream.video_id for stream in queued] == ["finishedGta"]
        saved = session.exec(select(Stream)).one()
        streamer = session.exec(select(Streamer)).one()

    assert saved.status == "queued"
    assert saved.duration_s == 3600
    assert saved.streamer_id == streamer.id


def test_watch_skips_streams_it_already_knows(engine: Engine, settings: Settings) -> None:
    looked_up: list[str] = []

    def recording_info(url: str) -> dict[str, Any]:
        looked_up.append(url)
        return fake_info(url)

    with Session(engine) as session:
        for _ in range(2):
            watcher.watch_once(
                session, settings, [streamer_config()],
                fetch_channel_feed=lambda _: FEED_XML, fetch_info=recording_info,
            )

        assert len(session.exec(select(Stream)).all()) == 1
    assert sum("finishedGta" in url for url in looked_up) == 1


def test_live_stream_is_picked_up_once_it_finishes(engine: Engine, settings: Settings) -> None:
    statuses = dict(LIVE_STATUS_BY_VIDEO)

    def changing_info(url: str) -> dict[str, Any]:
        return {"live_status": statuses[url.rsplit("=", 1)[1]]}

    with Session(engine) as session:
        run = lambda: watcher.watch_once(
            session, settings, [streamer_config()],
            fetch_channel_feed=lambda _: FEED_XML, fetch_info=changing_info,
        )
        run()
        statuses["stillLiveGt"] = "was_live"
        queued = run()

        assert [stream.video_id for stream in queued] == ["stillLiveGt"]


def test_channels_without_clipping_permission_are_not_fetched(
    engine: Engine, settings: Settings
) -> None:
    fetched: list[str] = []

    def recording_feed(channel_id: str) -> str:
        fetched.append(channel_id)
        return FEED_XML

    streamers = [streamer_config(), streamer_config(DISABLED_CHANNEL, allows_clipping=False)]
    with Session(engine) as session:
        watcher.watch_once(
            session, settings, streamers,
            fetch_channel_feed=recording_feed, fetch_info=fake_info,
        )

        assert len(session.exec(select(Streamer)).all()) == 2
    assert fetched == [ENABLED_CHANNEL]


def test_one_failing_channel_does_not_stop_the_others(engine: Engine, settings: Settings) -> None:
    def flaky_feed(channel_id: str) -> str:
        if channel_id == DISABLED_CHANNEL:
            raise TimeoutError("feed timed out")
        return FEED_XML

    streamers = [streamer_config(DISABLED_CHANNEL), streamer_config()]
    with Session(engine) as session:
        queued = watcher.watch_once(
            session, settings, streamers, fetch_channel_feed=flaky_feed, fetch_info=fake_info,
        )

        assert [stream.video_id for stream in queued] == ["finishedGta"]


def test_failed_video_lookup_is_tried_again_next_pass(engine: Engine, settings: Settings) -> None:
    def failing_info(url: str) -> dict[str, Any]:
        raise TimeoutError("lookup timed out")

    with Session(engine) as session:
        first = watcher.watch_once(
            session, settings, [streamer_config()],
            fetch_channel_feed=lambda _: FEED_XML, fetch_info=failing_info,
        )
        second = watcher.watch_once(
            session, settings, [streamer_config()],
            fetch_channel_feed=lambda _: FEED_XML, fetch_info=fake_info,
        )

        assert first == []
        assert [stream.video_id for stream in second] == ["finishedGta"]


def test_sync_updates_changed_streamer_details(engine: Engine) -> None:
    with Session(engine) as session:
        watcher.sync_streamers(session, [streamer_config(allows_clipping=False)])
        watcher.sync_streamers(session, [streamer_config(allows_clipping=True)])

        assert session.exec(select(Streamer)).one().allows_clipping is True


def test_watch_loop_survives_a_failed_pass() -> None:
    class StopLoop(Exception):
        pass

    passes: list[int] = []
    sleeps: list[float] = []

    def run_pass() -> None:
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("temporary problem")

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise StopLoop

    with pytest.raises(StopLoop):
        watcher.watch_loop(run_pass, 600, sleep=sleep)

    assert len(passes) == 2
    assert sleeps == [600, 600]
