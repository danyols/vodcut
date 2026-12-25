"""Caption grouping, timestamp maths and ASS output."""

from __future__ import annotations

from itertools import pairwise

import pytest

from vodcut.render.captions import Caption, Word, ass_document, ass_text, ass_time, group_words, words_at_once


def words(*items: tuple[float, float, str]) -> list[Word]:
    return [Word(*item) for item in items]


def test_words_are_grouped_up_to_the_word_limit() -> None:
    spoken = words((0, 0.2, "one"), (0.2, 0.4, "two"), (0.4, 0.6, "three"), (0.6, 0.8, "four"))
    assert group_words(spoken, max_words=3, max_chars=99, max_gap_s=1) == [
        Caption(0, 0.6, "one two three"),
        Caption(0.6, 0.8, "four"),
    ]


def test_a_long_line_is_split_before_it_overflows() -> None:
    spoken = words((0, 0.2, "absolutely"), (0.2, 0.4, "ridiculous"))
    assert [c.text for c in group_words(spoken, 9, max_chars=15, max_gap_s=1)] == ["absolutely", "ridiculous"]


def test_a_word_longer_than_the_limit_still_appears() -> None:
    assert [c.text for c in group_words(words((0, 1, "aaaaaaaaaa")), 3, 5, 1)] == ["aaaaaaaaaa"]


def test_a_pause_starts_a_new_caption_and_leaves_the_screen_empty() -> None:
    spoken = words((0, 0.5, "wait"), (3.0, 3.5, "what"))
    assert group_words(spoken, 3, 99, max_gap_s=1.0) == [Caption(0, 0.5, "wait"), Caption(3.0, 3.5, "what")]


def test_a_short_gap_between_captions_is_closed_so_text_does_not_flicker() -> None:
    spoken = words((0, 0.5, "a"), (0.7, 1.0, "b"))
    assert group_words(spoken, 1, 99, max_gap_s=1.0) == [Caption(0, 0.7, "a"), Caption(0.7, 1.0, "b")]


def test_captions_never_overlap_even_if_the_word_times_do() -> None:
    first, second = group_words(words((0, 1.2, "a"), (1.0, 1.5, "b")), 1, 99, 1.0)
    assert first.end_s == second.start_s == 1.0


def test_blank_words_are_ignored() -> None:
    assert group_words(words((0, 1, "  "), (1, 2, " hi ")), 3, 99, 1) == [Caption(1, 2, "hi")]
    assert group_words([], 3, 99, 1) == []


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0:00:00.00"), (1.234, "0:00:01.23"), (59.999, "0:01:00.00"), (3661.5, "1:01:01.50")],
)
def test_ass_time_carries_when_it_rounds_up(seconds: float, text: str) -> None:
    assert ass_time(seconds) == text


def test_spoken_text_cannot_become_styling_commands() -> None:
    assert ass_text(r"{\b1}") == "\\{\\\u2060b1\\}"
    assert "\n" not in ass_text("a\nb")


def test_document_has_one_line_per_caption_on_a_vertical_canvas() -> None:
    text = ass_document([Caption(0, 1, "hi"), Caption(1, 2, "there, you")])
    assert "PlayResX: 1080\nPlayResY: 1920" in text
    assert "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,hi\n" in text
    assert text.endswith(",,there, you\n")  # commas are fine in the last field


def test_words_with_no_or_backward_times_still_get_readable_captions() -> None:
    spoken = words((1.0, 1.0, "a"), (0.5, 1.5, "b"), (1.0, 1.0, "c"))
    captions = group_words(spoken, 1, 99, 1.0)
    assert [c.text for c in captions] == ["a", "b", "c"]
    assert all(c.end_s - c.start_s >= 0.19 for c in captions)
    assert all(x.end_s <= y.start_s for x, y in pairwise(captions))


def test_a_sentence_end_starts_a_new_caption() -> None:
    spoken = words((0, 0.2, "an"), (0.2, 0.4, "assist."), (0.4, 0.6, "Ladies"), (0.6, 0.8, "and"))
    assert [c.text for c in group_words(spoken, 4, 99, 1)] == ["an assist.", "Ladies and"]


def events(text: str) -> list[tuple[str, str, str, str]]:
    fields = [line.split(",", 9) for line in text.splitlines() if line.startswith("Dialogue")]
    return [(f[1], f[2], f[3], f[9]) for f in fields]


def test_highlight_shows_the_whole_line_with_the_spoken_word_in_yellow() -> None:
    captions = group_words(words((1, 1.5, "get"), (1.6, 2.0, "the"), (2.0, 2.4, "ball")), 4, 99, 1)
    yellow, white = r"{\c&H00E1FF&}", r"{\c&HFFFFFF&}"
    assert events(ass_document(captions, "highlight")) == [
        ("0:00:01.00", "0:00:01.60", "Default", f"{yellow}get{white} the ball"),
        ("0:00:01.60", "0:00:02.00", "Default", f"get {yellow}the{white} ball"),
        ("0:00:02.00", "0:00:02.40", "Default", f"get the {yellow}ball{white}"),
    ]


def test_highlight_never_overlaps_or_goes_backwards_when_word_times_do() -> None:
    spoken = words((1.0, 1.0, "a"), (0.5, 3.0, "b"), (0.9, 1.1, "c"))
    shown = events(ass_document(group_words(spoken, 4, 99, 1), "highlight"))
    assert shown
    assert all(start < end for start, end, _, _ in shown)
    assert all(x[1] == y[0] for x, y in pairwise(shown))


def test_big_shows_at_most_two_words_in_capitals() -> None:
    assert [words_at_once(style, 4) for style in ("plain", "highlight", "big")] == [4, 4, 2]
    assert words_at_once("big", 1) == 1
    captions = [Caption(0, 1, "get the"), Caption(1, 2, "extraordinarily")]
    assert events(ass_document(captions, "big")) == [
        ("0:00:00.00", "0:00:01.00", "Big", "GET THE"),
        ("0:00:01.00", "0:00:02.00", "Big", r"{\fs92}EXTRAORDINARILY"),
    ]
