import numpy as np
import pytest

from clipper.editor import captions
from clipper.editor.captions import TimedLine, TimedWord

WORDS = [
    {"word": "भाई", "start": 11.0, "end": 11.4},
    {"word": "hello", "start": 11.5, "end": 11.9},
    {"word": "गायब", "start": 13.0, "end": 13.3},
    {"word": "world", "start": 16.0, "end": 16.4},
]


def word(text: str, start: float, end: float | None = None) -> TimedWord:
    return TimedWord(text, start, end if end is not None else start + 0.3)


def test_times_shift_through_jump_cuts() -> None:
    ranges = [(0.0, 2.0), (5.0, 8.0)]

    assert captions.map_time(1.0, ranges) == 1.0
    assert captions.map_time(3.0, ranges) is None
    assert captions.map_time(6.0, ranges) == 3.0
    assert captions.output_duration(ranges) == 5.0


def test_empty_keep_ranges_mean_the_whole_clip() -> None:
    assert captions.keep_ranges_or_all([], 25.0) == [(0.0, 25.0)]


def test_caption_words_use_corrected_text_and_clip_timing() -> None:
    overrides = [{"index": 0, "text": "bhai"}, {"index": 3, "text": "world"}]

    words = captions.timed_caption_words(WORDS, overrides, 10.0, [(0.0, 2.0), (5.0, 8.0)])

    assert [item.text for item in words] == ["BHAI", "WORLD"]
    assert words[0].start == pytest.approx(1.0)
    assert words[1].start == pytest.approx(3.0)


def test_without_corrections_only_latin_words_are_shown() -> None:
    words = captions.timed_caption_words(WORDS, [], 10.0, [(0.0, 10.0)])

    assert [item.text for item in words] == ["HELLO", "WORLD"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("what the fuck", "what the f**k"), ("Motherfucker", "M**********r"), ("shit!", "s**t!"), ("bro", "bro")],
)
def test_swearing_is_censored_like_viral_clips(text: str, expected: str) -> None:
    assert captions.censor(text) == expected


def test_lines_hold_at_most_two_words_and_split_at_pauses() -> None:
    words = [word("A", 0.0), word("B", 0.35), word("C", 0.7), word("D", 3.0)]

    assert [[item.text for item in group] for group in captions.group_words(words)] == [
        ["A", "B"], ["C"], ["D"],
    ]


def test_lines_split_when_the_layout_changes() -> None:
    words = [word("A", 0.0), TimedWord("B", 0.3, 0.5, captions.LOWER_THIRD_Y)]

    assert len(captions.group_words(words)) == 2


def test_words_take_their_height_from_the_scene() -> None:
    words = captions.timed_caption_words(
        WORDS, [], 10.0, [(0.0, 10.0)], lambda time_s: 640 if time_s < 3 else 1380
    )

    assert [(item.text, item.y) for item in words] == [("HELLO", 640), ("WORLD", 1380)]


def test_current_word_is_yellow_and_each_line_pops_in() -> None:
    events = captions.caption_events([word("ONE", 1.0), word("TWO", 1.4)])

    assert len(events) == 2
    assert f"{{\\c{captions.HIGHLIGHT_COLOR}}}ONE" in events[0]
    assert f"{{\\c{captions.HIGHLIGHT_COLOR}}}TWO" in events[1]
    assert "\\fscx118" in events[0] and "\\fscx118" not in events[1]
    assert "\\pos(540,640)" in events[0]


def test_a_line_disappears_before_the_next_one_appears() -> None:
    events = captions.caption_events([word("ONE", 1.0, 1.2), word("TWO", 1.25, 1.4), word("THREE", 1.5, 1.7)])

    first_line_end = events[1].split(",")[2]
    second_line_start = events[2].split(",")[1]
    assert first_line_end == second_line_start == "0:00:01.50"


def test_teaser_opens_on_the_payoff_only_when_it_comes_late() -> None:
    assert captions.teaser_range(11.0, 24.0) == (10.7, 12.2)
    assert captions.teaser_range(3.0, 24.0) is None
    assert captions.teaser_range(None, 24.0) is None


def test_shifting_moves_words_and_lines_later() -> None:
    assert captions.shift_words([word("A", 1.0, 1.3)], 1.5)[0].start == 2.5
    assert captions.shift_lines([TimedLine("X", 2.0, 640)], 1.5)[0].at_s == 3.5


def test_black_tail_is_found_only_at_the_end() -> None:
    from clipper.editor import render

    log = (
        "[blackdetect @ 0] black_start:4.0 black_end:4.5 black_duration:0.5\n"
        "[blackdetect @ 0] black_start:34.8 black_end:35.7 black_duration:0.9\n"
    )

    assert render.black_tail_start(log, 35.7) == 34.8
    assert render.black_tail_start(log.splitlines()[0], 35.7) is None


def test_ass_time_format() -> None:
    assert captions.ass_time(3661.25) == "1:01:01.25"


def test_text_cannot_inject_subtitle_commands() -> None:
    assert captions.escape_ass("hi {\\pos(0,0)}\nthere") == "hi (/pos(0,0)) there"


def test_subtitle_file_has_hook_actions_and_credit_without_boxes() -> None:
    subtitles = captions.build_ass(
        [word("BHAI", 0.5)], "he was not ready", "someone", [TimedLine("*screams*", 3.0, 1250)], 20.0,
    )

    assert "PlayResY: 1920" in subtitles
    assert "HE WAS NOT READY" in subtitles
    assert "*SCREAMS*" in subtitles and "\\pos(540,1100)" in subtitles
    assert "@someone" in subtitles
    assert ",3,18," not in subtitles


def test_no_credit_without_a_handle() -> None:
    assert "Credit,," not in captions.build_ass([word("BHAI", 0.5)], "", None, [], 5.0)


def test_zoom_picks_the_loudest_separate_seconds_inside_the_clip() -> None:
    loudness = np.zeros(100)
    loudness[[5, 20, 21, 30, 90]] = [1.0, 0.9, 0.8, 0.7, 1.0]

    assert captions.select_zoom_seconds(loudness, 10, 40) == [20, 30]


def test_zoom_punches_are_kept_apart() -> None:
    assert captions.merge_zoom_starts([5.0, 1.0, 1.5, 9.0, 6.0]) == [1.0, 5.0, 9.0]


def test_zoom_expression_handles_none_and_several_moments() -> None:
    assert captions.zoom_expression([]) == "1"
    expression = captions.zoom_expression([1.0, 5.0])
    assert expression.startswith(f"1+{captions.ZOOM_AMOUNT}*max(")
    assert "t-5.000" in expression


def test_windows_subtitle_paths_are_escaped_for_ffmpeg() -> None:
    assert captions.subtitle_path_for_filter(r"F:\my clips\it's.ass") == r"F\:/my clips/it\'s.ass"
