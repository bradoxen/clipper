import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from sqlmodel import Session, select

from clipper import downloader
from clipper.config import Settings, StreamerConfig
from clipper.db import Stream, Streamer

logger = logging.getLogger(__name__)

FEED_BASE_URL = "https://www.youtube.com/feeds/videos.xml"
FEED_TIMEOUT_S = 30
FEED_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
}


@dataclass(frozen=True)
class FeedEntry:
    video_id: str
    title: str


def parse_feed(feed_xml: str) -> list[FeedEntry]:
    root = ElementTree.fromstring(feed_xml)
    entries = []
    for entry in root.findall("atom:entry", FEED_NAMESPACES):
        video_id = entry.findtext("yt:videoId", namespaces=FEED_NAMESPACES)
        title = entry.findtext("atom:title", namespaces=FEED_NAMESPACES)
        if video_id and title:
            entries.append(FeedEntry(video_id=video_id, title=title))
    return entries


def title_matches(title: str, keywords: Iterable[str]) -> bool:
    for keyword in keywords:
        phrase = r"\s+".join(re.escape(word) for word in keyword.split())
        if re.search(rf"(?<!\w){phrase}(?!\w)", title, re.IGNORECASE):
            return True
    return False


def fetch_feed(channel_id: str) -> str:
    url = f"{FEED_BASE_URL}?{urlencode({'channel_id': channel_id})}"
    request = Request(url, headers={"User-Agent": "clipper"})

    def read_feed() -> str:
        with urlopen(request, timeout=FEED_TIMEOUT_S) as response:
            return response.read().decode("utf-8")

    return downloader.with_retries(read_feed, f"Reading feed of {channel_id}")


def sync_streamers(session: Session, streamers: Iterable[StreamerConfig]) -> None:
    for config in streamers:
        streamer = session.exec(
            select(Streamer).where(Streamer.channel_id == config.channel_id)
        ).first()
        if streamer is None:
            streamer = Streamer(channel_id=config.channel_id, name=config.name, handle=config.handle)
        streamer.name = config.name
        streamer.handle = config.handle
        streamer.allows_clipping = config.allows_clipping
        streamer.facecam_crop = config.facecam_crop.model_dump() if config.facecam_crop else None
        streamer.notes = config.notes
        session.add(streamer)
    session.commit()


def _queue_new_streams(
    session: Session,
    streamer: Streamer,
    entries: list[FeedEntry],
    keywords: list[str],
    fetch_info: Callable[[str], dict[str, Any]],
) -> list[Stream]:
    queued = []
    for entry in entries:
        if not title_matches(entry.title, keywords):
            continue
        known = session.exec(select(Stream).where(Stream.video_id == entry.video_id)).first()
        if known is not None:
            continue
        try:
            info = fetch_info(downloader.video_url(entry.video_id))
        except Exception as error:
            logger.warning("Skipping %s for now: %s", entry.video_id, error)
            continue
        # Live or upcoming videos are not stored, so the next pass checks them again.
        if not downloader.is_finished_livestream(info):
            continue
        stream = Stream(
            video_id=entry.video_id,
            title=entry.title,
            duration_s=info.get("duration"),
            streamer_id=streamer.id,
        )
        session.add(stream)
        session.commit()
        session.refresh(stream)
        queued.append(stream)
    return queued


def watch_once(
    session: Session,
    settings: Settings,
    streamers: list[StreamerConfig],
    fetch_channel_feed: Callable[[str], str] = fetch_feed,
    fetch_info: Callable[[str], dict[str, Any]] = downloader.fetch_video_info,
) -> list[Stream]:
    sync_streamers(session, streamers)
    queued: list[Stream] = []
    for config in streamers:
        if not config.allows_clipping:
            continue
        streamer = session.exec(
            select(Streamer).where(Streamer.channel_id == config.channel_id)
        ).one()
        try:
            entries = parse_feed(fetch_channel_feed(config.channel_id))
        except Exception as error:
            logger.warning("Could not check %s: %s", config.name, error)
            continue
        queued.extend(
            _queue_new_streams(session, streamer, entries, settings.title_keywords, fetch_info)
        )
    return queued


def watch_loop(
    run_pass: Callable[[], Any],
    interval_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    while True:
        try:
            run_pass()
        except Exception:
            logger.exception("Watch pass failed; trying again at the next interval")
        sleep(interval_s)
