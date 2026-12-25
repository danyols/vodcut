"""Captions: spoken words with timestamps in, an ASS subtitle file out.

All pure. Times are seconds from the start of the clip, not of the VOD.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

WIDTH, HEIGHT = 1080, 1920
MIN_CAPTION_S = 0.2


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


def group_words(words: Sequence[Word], max_words: int, max_chars: int, max_gap_s: float) -> list[Caption]:
    """Group words into short captions, a few words at a time.

    A new caption starts when the current one is full or the speaker pauses for longer than
    ``max_gap_s``. Over a shorter gap a caption stays up until the next one, so the text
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
        captions.append(Caption(starts[index], end_s, " ".join(w.text for w in group)))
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

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_document(captions: Sequence[Caption]) -> str:
    lines = [
        f"Dialogue: 0,{ass_time(c.start_s)},{ass_time(c.end_s)},Default,,0,0,0,,{ass_text(c.text)}\n"
        for c in captions
    ]
    return _HEADER + "".join(lines)
