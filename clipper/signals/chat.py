import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from clipper.signals.common import normalize_signal, smooth, zscore_signal

logger = logging.getLogger(__name__)

SMOOTHING_WINDOW_S = 10
BASELINE_WINDOW_S = 600
KEYWORD_SCALE_FLOOR = 0.2
FLOOD_BUCKET_S = 5


@dataclass(frozen=True)
class ChatMessage:
    time_s: float
    text: str


def _run_text(run: dict[str, Any]) -> str:
    if "text" in run:
        return run["text"]
    emoji = run.get("emoji") or {}
    shortcuts = emoji.get("shortcuts") or []
    if emoji.get("isCustomEmoji"):
        return shortcuts[0] if shortcuts else ""
    # For standard emoji the id is the character itself, which keywords can match.
    return emoji.get("emojiId") or (shortcuts[0] if shortcuts else "")


def _messages_from_line(item: dict[str, Any]) -> list[ChatMessage]:
    replay = item.get("replayChatItemAction") or {}
    offset_ms = replay.get("videoOffsetTimeMsec")
    if offset_ms is None:
        return []
    time_s = int(offset_ms) / 1000
    if time_s < 0:
        return []

    messages = []
    for action in replay.get("actions") or []:
        chat_item = (action.get("addChatItemAction") or {}).get("item") or {}
        # Only plain messages count: paid, membership and gift items use other renderers.
        renderer = chat_item.get("liveChatTextMessageRenderer")
        if renderer is None:
            continue
        runs = (renderer.get("message") or {}).get("runs") or []
        text = "".join(_run_text(run) for run in runs).strip()
        if text:
            messages.append(ChatMessage(time_s=time_s, text=text))
    return messages


def parse_chat(path: Path) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    skipped_lines = 0
    with path.open(encoding="utf-8") as chat_file:
        for line in chat_file:
            if not line.strip():
                continue
            try:
                messages.extend(_messages_from_line(json.loads(line)))
            except (ValueError, TypeError, AttributeError):
                skipped_lines += 1
    if skipped_lines:
        logger.warning("Skipped %d unreadable chat lines in %s", skipped_lines, path)
    return messages


def messages_in_range(path: Path, start_s: float, end_s: float) -> list[ChatMessage]:
    return [message for message in parse_chat(path) if start_s <= message.time_s < end_s]


def damped_counts(messages: list[ChatMessage], length: int) -> np.ndarray:
    """Messages per second where floods of the same text count much less.

    When a streamer asks chat to "type W", hundreds of copies arrive without any real
    moment behind them, so identical texts in a short bucket add up as a square root.
    """
    buckets: dict[tuple[int, str], list[int]] = {}
    for message in messages:
        second = int(message.time_s)
        if second >= length:
            continue
        key = (second // FLOOD_BUCKET_S, normalize_stretched_text(message.text).casefold().strip())
        buckets.setdefault(key, []).append(second)
    counts = np.zeros(length, dtype=np.float64)
    for seconds in buckets.values():
        weight = np.sqrt(len(seconds)) / len(seconds)
        for second in seconds:
            counts[second] += weight
    return counts


def chat_velocity(messages: list[ChatMessage], length: int) -> np.ndarray:
    return zscore_signal(smooth(damped_counts(messages, length), SMOOTHING_WINDOW_S), BASELINE_WINDOW_S)


def normalize_stretched_text(text: str) -> str:
    """Shorten stretched chat like 'gggg' and 'hahahaha' so one keyword matches them all."""
    shortened_letters = re.sub(r"(\w)\1{2,}", r"\1\1", text)
    return re.sub(r"(\w\w)\1{3,}", r"\1\1\1", shortened_letters)


def _keyword_patterns(weights: dict[str, float]) -> list[tuple[re.Pattern[str], float]]:
    return [
        (re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.IGNORECASE), weight)
        for keyword, weight in weights.items()
    ]


def chat_keywords(
    messages: list[ChatMessage], weights: dict[str, float], length: int
) -> np.ndarray:
    patterns = _keyword_patterns(weights)
    hits = np.zeros(length, dtype=np.float64)
    copies: dict[tuple[int, str], int] = {}
    for message in messages:
        second = int(message.time_s)
        if second >= length:
            continue
        text = normalize_stretched_text(message.text)
        key = (second // FLOOD_BUCKET_S, text.casefold().strip())
        copies[key] = copies.get(key, 0) + 1
        # Repeated copies of one message fade out, so a requested flood cannot fake a spike.
        damping = 1 / np.sqrt(copies[key])
        hits[second] += damping * sum(weight for pattern, weight in patterns if pattern.search(text))
    return normalize_signal(smooth(hits, SMOOTHING_WINDOW_S), KEYWORD_SCALE_FLOOR)
