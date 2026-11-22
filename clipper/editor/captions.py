"""Subtitle layers in the style measured on viral streamer Shorts (docs/VIRAL_SHORTS_RESEARCH.md)."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from clipper.editor.layout import FACECAM_HEIGHT, OUTPUT_HEIGHT, OUTPUT_WIDTH

HIGHLIGHT_COLOR = "&H0000D4FF&"
MAX_WORDS_PER_LINE = 2
MAX_GAP_IN_LINE_S = 0.5
MAX_WORD_HOLD_S = 0.5
HOOK_DURATION_S = 1.6
ACTION_CAPTION_DURATION_S = 1.1
ACTION_CAPTION_OFFSET_Y = 150
LOWER_THIRD_Y = 1380
CENTER_Y = 1000
HOOK_Y = 300
CREDIT_MARGIN = 40
ZOOM_RAMP_S = 0.08
ZOOM_HOLD_S = 0.5
ZOOM_AMOUNT = 0.12
ZOOM_COUNT = 4
ZOOM_MIN_GAP_S = 2.5
POP_IN = "\\fscx118\\fscy118\\t(0,90,\\fscx100\\fscy100)"
TEASER_MIN_PAYOFF_S = 5.0
TEASER_LEAD_S = 0.3
TEASER_LENGTH_S = 1.5
# Viral clips show swear words censored rather than removing them.
CENSORED_WORDS = (
    "motherfucker", "motherfucking", "fucking", "fucked", "fuck", "shit", "bitch",
    "nigga", "nigger", "pussy", "dick", "asshole", "bastard",
)


@dataclass(frozen=True)
class TimedWord:
    text: str
    start: float
    end: float
    y: int = FACECAM_HEIGHT


@dataclass(frozen=True)
class TimedLine:
    text: str
    at_s: float
    y: int


def censor(text: str) -> str:
    def hide(match: re.Match[str]) -> str:
        word = match.group(0)
        return word[0] + "*" * (len(word) - 2) + word[-1] if len(word) > 2 else word[0] + "*"

    pattern = r"\b(" + "|".join(CENSORED_WORDS) + r")\w*"
    return re.sub(pattern, hide, text, flags=re.IGNORECASE)


def keep_ranges_or_all(ranges: Sequence[Sequence[float]], duration_s: float) -> list[tuple[float, float]]:
    return [(float(start), float(end)) for start, end in ranges] or [(0.0, duration_s)]


def output_duration(ranges: Sequence[tuple[float, float]]) -> float:
    return sum(end - start for start, end in ranges)


def map_time(time_s: float, ranges: Sequence[tuple[float, float]]) -> float | None:
    """Convert a time in the uncut clip to the edited clip, or None if it was cut out."""
    elapsed = 0.0
    for start, end in ranges:
        if start <= time_s < end:
            return elapsed + time_s - start
        elapsed += end - start
    return None


def timed_caption_words(
    words: Sequence[dict[str, Any]], overrides: Sequence[dict[str, Any]],
    clip_offset_s: float, ranges: Sequence[tuple[float, float]],
    height_at: Callable[[float], int] = lambda _time: FACECAM_HEIGHT,
) -> list[TimedWord]:
    texts = {int(item["index"]): str(item["text"]) for item in overrides}
    result: list[TimedWord] = []
    for index, word in enumerate(words):
        # Caption fonts cannot draw every script, so unconverted non-Latin words are left out.
        text = texts.get(index) if texts else (word["word"] if word["word"].isascii() else None)
        uncut_time = float(word["start"]) - clip_offset_s
        start = map_time(uncut_time, ranges)
        if not text or start is None:
            continue
        length = max(0.08, float(word["end"]) - float(word["start"]))
        result.append(TimedWord(censor(text.strip()).upper(), start, start + length, height_at(uncut_time)))
    return result


def group_words(words: Sequence[TimedWord]) -> list[list[TimedWord]]:
    groups: list[list[TimedWord]] = []
    for word in words:
        current = groups[-1] if groups else None
        fits = (
            current is not None
            and len(current) < MAX_WORDS_PER_LINE
            and word.start - current[-1].end <= MAX_GAP_IN_LINE_S
            and word.y == current[-1].y
        )
        if fits:
            current.append(word)
        else:
            groups.append([word])
    return groups


def ass_time(seconds: float) -> str:
    centiseconds = round(max(0.0, seconds) * 100)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole:02d}.{fraction:02d}"


def escape_ass(text: str) -> str:
    return " ".join(text.replace("\\", "/").replace("{", "(").replace("}", ")").split())


def _dialogue(start: float, end: float, style: str, text: str) -> str:
    return f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}"


def caption_events(words: Sequence[TimedWord]) -> list[str]:
    events = []
    groups = group_words(words)
    for group_index, group in enumerate(groups):
        y = group[0].y
        # A line must disappear before the next one appears, or the two overlap on screen.
        following = groups[group_index + 1][0].start if group_index + 1 < len(groups) else None
        for position, word in enumerate(group):
            next_start = group[position + 1].start if position + 1 < len(group) else None
            end = next_start if next_start is not None else word.end + MAX_WORD_HOLD_S
            if next_start is None and following is not None:
                end = min(end, following)
            parts = [
                f"{{\\c{HIGHLIGHT_COLOR}}}{escape_ass(item.text)}{{\\c&HFFFFFF&}}"
                if index == position else escape_ass(item.text)
                for index, item in enumerate(group)
            ]
            pop = POP_IN if position == 0 else ""
            text = f"{{\\an5\\pos({OUTPUT_WIDTH // 2},{y}){pop}}}" + " ".join(parts)
            events.append(_dialogue(word.start, end, "Caption", text))
    return events


def build_ass(
    words: Sequence[TimedWord], hook: str, handle: str | None,
    action_captions: Sequence[TimedLine], duration_s: float,
) -> str:
    center = OUTPUT_WIDTH // 2
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUTPUT_WIDTH}
PlayResY: {OUTPUT_HEIGHT}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial Black,112,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,9,4,5,40,40,0,1
Style: Hook,Arial Black,92,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,9,4,5,50,50,0,1
Style: Action,Arial Black,84,{HIGHLIGHT_COLOR},&H00FFFFFF,&H00000000,&H96000000,-1,-1,0,0,100,100,0,0,1,8,4,5,40,40,0,1
Style: Credit,Arial,34,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,1,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = caption_events(words)
    if hook.strip():
        start_tags = f"{{\\an5\\pos({center},{HOOK_Y}){POP_IN}}}"
        events.append(
            _dialogue(0, min(HOOK_DURATION_S, duration_s), "Hook", start_tags + escape_ass(hook.upper()))
        )
    for line in action_captions:
        end = min(duration_s, line.at_s + ACTION_CAPTION_DURATION_S)
        if line.at_s < end:
            y = max(HOOK_Y, line.y - ACTION_CAPTION_OFFSET_Y)
            tags = f"{{\\an5\\pos({center},{y}){POP_IN}}}"
            events.append(_dialogue(line.at_s, end, "Action", tags + escape_ass(line.text.upper())))
    if handle:
        position = f"{{\\an1\\pos({CREDIT_MARGIN},{OUTPUT_HEIGHT - CREDIT_MARGIN})}}"
        events.append(_dialogue(0, duration_s, "Credit", f"{position}@{escape_ass(handle)}"))
    return header + "\n".join(events) + "\n"


def shift_words(words: Sequence[TimedWord], offset_s: float) -> list[TimedWord]:
    return [TimedWord(word.text, word.start + offset_s, word.end + offset_s, word.y) for word in words]


def shift_lines(lines: Sequence[TimedLine], offset_s: float) -> list[TimedLine]:
    return [TimedLine(line.text, line.at_s + offset_s, line.y) for line in lines]


def teaser_range(payoff_s: float | None, duration_s: float) -> tuple[float, float] | None:
    """A flash-forward of the payoff shown first, so the Short opens mid-reaction."""
    if payoff_s is None or payoff_s < TEASER_MIN_PAYOFF_S:
        return None
    start = max(0.0, payoff_s - TEASER_LEAD_S)
    return start, min(duration_s, start + TEASER_LENGTH_S)


def select_zoom_seconds(loudness: np.ndarray, start_s: float, end_s: float) -> list[int]:
    first, last = max(0, int(start_s)), min(len(loudness), int(end_s))
    order = sorted(range(first, last), key=lambda second: (-float(loudness[second]), second))
    chosen: list[int] = []
    for second in order:
        if float(loudness[second]) <= 0 or len(chosen) == ZOOM_COUNT:
            break
        if all(abs(second - other) >= ZOOM_MIN_GAP_S for other in chosen):
            chosen.append(second)
    return sorted(chosen)


def merge_zoom_starts(times: Sequence[float]) -> list[float]:
    """Keep zoom punches apart so they read as separate hits."""
    merged: list[float] = []
    for time in sorted(times):
        if not merged or time - merged[-1] >= ZOOM_MIN_GAP_S:
            merged.append(time)
    return merged


def zoom_expression(start_times: Sequence[float]) -> str:
    if not start_times:
        return "1"
    total = ZOOM_RAMP_S * 2 + ZOOM_HOLD_S
    envelopes = [
        f"min(clip((t-{start:.3f})/{ZOOM_RAMP_S},0,1),clip(({start + total:.3f}-t)/{ZOOM_RAMP_S},0,1))"
        for start in start_times
    ]
    combined = envelopes[0]
    for envelope in envelopes[1:]:
        combined = f"max({combined},{envelope})"
    return f"1+{ZOOM_AMOUNT}*{combined}"


def subtitle_path_for_filter(path: str) -> str:
    return path.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
