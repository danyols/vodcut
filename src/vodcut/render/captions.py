"""Captions: spoken words with timestamps in, an ASS subtitle file out.

All pure. Times are seconds from the start of the clip, not of the VOD.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from vodcut.config import CaptionStyle

WIDTH, HEIGHT = 1080, 1920
MIN_CAPTION_S = 0.2
BIG_WORDS = 2
BIG_SIZE = 116
BIG_CHARS = 12  # what fits on a line at that size; a longer word is made smaller
_YELLOW = r"{\c&H00E1FF&}"  # blue, green, red
_WHITE = r"{\c&HFFFFFF&}"
_ENDS_SENTENCE = (".", "!", "?", "\u2026")


@dataclass(frozen=True)
class Word:
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Caption:
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] = field(default=(), compare=False)  # for styles that follow the speaker


def words_at_once(style: CaptionStyle, max_words: int) -> int:
    return min(BIG_WORDS, max_words) if style == "big" else max_words


def group_words(words: Sequence[Word], max_words: int, max_chars: int, max_gap_s: float) -> list[Caption]:
    """Group words into short captions, a few words at a time.

    A new caption starts when the current one is full, a sentence ends, or the speaker pauses for
    longer than ``max_gap_s``. Over a shorter gap a caption stays up until the next one, so the text
    does not flicker. Captions never overlap, even when the word times do.
    """
    groups: list[list[Word]] = []
    for word in words:
        text = word.text.strip()
        if not text:
            continue
        word = Word(word.start_s, word.end_s, text)
        current = groups[-1] if groups else []
        length = sum(len(w.text) + 1 for w in current) + len(text)
        if (
            current
            and len(current) < max_words
            and length <= max_chars
            and not current[-1].text.rstrip("\"'\u201d\u2019").endswith(_ENDS_SENTENCE)
            and word.start_s - current[-1].end_s <= max_gap_s
        ):
            current.append(word)
        else:
            groups.append([word])

    # Whisper sometimes gives words no length, or times that go backwards. Space the starts
    # out first; then every caption can last at least MIN_CAPTION_S without overlapping.
    starts: list[float] = []
    for group in groups:
        earliest = starts[-1] + MIN_CAPTION_S if starts else 0.0
        starts.append(max(group[0].start_s, earliest))

    captions: list[Caption] = []
    for index, group in enumerate(groups):
        end_s = max(group[-1].end_s, starts[index] + MIN_CAPTION_S)
        if index + 1 < len(groups) and starts[index + 1] - end_s <= max_gap_s:
            end_s = starts[index + 1]
        captions.append(Caption(starts[index], end_s, " ".join(w.text for w in group), tuple(group)))
    return captions


def ass_time(seconds: float) -> str:
    """``h:mm:ss.cc``. Rounded once, as a whole, so 59.999 becomes 1:00.00 and not 0:60.00."""
    total = round(seconds * 100)
    minutes, centis = divmod(total, 6000)
    return f"{minutes // 60}:{minutes % 60:02d}:{centis // 100:02d}.{centis % 100:02d}"


def ass_text(text: str) -> str:
    """Escape text so that nothing in it is read as an ASS override or line break.

    ASS has no escape for a backslash, so an invisible word joiner is put after it.
    """
    text = " ".join(text.split())
    return text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, \
Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Default,Arial,84,&H00FFFFFF,&H00000000,&H80000000,-1,0,1,6,2,2,80,80,420
Style: Big,Arial,{BIG_SIZE},&H00FFFFFF,&H00000000,&H80000000,-1,0,1,9,3,2,60,60,400

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _event(start_s: float, end_s: float, style: str, text: str) -> str:
    return f"Dialogue: 0,{ass_time(start_s)},{ass_time(end_s)},{style},,0,0,0,,{text}\n"


def _highlight(caption: Caption) -> list[str]:
    """The same line once per word, each time with the word being said in yellow."""
    words = caption.words
    starts = [caption.start_s]
    for word in words[1:]:  # word times can go backwards, or run past the caption
        starts.append(min(max(word.start_s, starts[-1]), caption.end_s))
    lines = []
    for index, (start_s, end_s) in enumerate(pairwise([*starts, caption.end_s])):
        if ass_time(start_s) == ass_time(end_s):
            continue
        shown = [ass_text(w.text) for w in words]
        shown[index] = f"{_YELLOW}{shown[index]}{_WHITE}"
        lines.append(_event(start_s, end_s, "Default", " ".join(shown)))
    return lines


def _big(caption: Caption) -> str:
    text = caption.text.upper()
    longest = max(len(word) for word in text.split())
    size = f"{{\\fs{BIG_SIZE * BIG_CHARS // longest}}}" if longest > BIG_CHARS else ""
    return _event(caption.start_s, caption.end_s, "Big", size + ass_text(text))


def ass_document(captions: Sequence[Caption], style: CaptionStyle = "plain") -> str:
    lines: list[str] = []
    for caption in captions:
        if style == "highlight" and caption.words:
            lines += _highlight(caption)
        elif style == "big":
            lines.append(_big(caption))
        else:
            lines.append(_event(caption.start_s, caption.end_s, "Default", ass_text(caption.text)))
    return _HEADER + "".join(lines)
