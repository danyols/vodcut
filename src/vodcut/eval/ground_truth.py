"""Ground truth: from raw Twitch clips to the distinct moments viewers clipped."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Clip:
    """One viewer-created clip, positioned in the VOD."""

    id: str
    start_s: float
    duration_s: float
    view_count: int = 0

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


@dataclass(frozen=True)
class Moment:
    """A stretch of the VOD covered by one or more overlapping clips."""

    start_s: float
    end_s: float
    clip_count: int
    views: int

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def usable_clips(raw: Iterable[Mapping[str, Any]], video_id: str) -> tuple[list[Clip], dict[str, int]]:
    """Filter raw Helix clip objects to those usable as ground truth for one VOD.

    Returns the clips and a count of what was dropped and why, which goes into EVAL.md:
    how much ground truth was unusable is part of an honest result.

    Per the Helix docs, `video_id` is "" when the VOD is gone, and `vod_offset` is null
    when the VOD is unavailable or the offset has not been computed yet.

    The docs also say `vod_offset` is where the clip starts. It is where the clip ENDS:
    locating 20 real clips in their VODs by their audio put every end within 2 s of the
    offset (DECISIONS.md D20).
    """
    dropped = {"other_video": 0, "no_video": 0, "no_offset": 0, "bad_duration": 0, "duplicate": 0}
    clips: list[Clip] = []
    seen: set[str] = set()
    for item in raw:
        clip_video = str(item.get("video_id") or "")
        if not clip_video:
            dropped["no_video"] += 1
            continue
        if clip_video != video_id:
            dropped["other_video"] += 1
            continue
        offset = _number(item.get("vod_offset"))
        if offset is None or offset <= 0:
            dropped["no_offset"] += 1
            continue
        duration = _number(item.get("duration"))
        if duration is None or duration <= 0:
            dropped["bad_duration"] += 1
            continue
        clip_id = str(item.get("id") or "")
        if clip_id in seen:  # Helix says paginated lists can repeat items
            dropped["duplicate"] += 1
            continue
        seen.add(clip_id)
        views = _number(item.get("view_count"))
        start = max(0.0, offset - duration)
        clips.append(Clip(clip_id, start, offset - start, int(views) if views is not None else 0))
    return clips, dropped


def merge_moments(clips: Sequence[Clip]) -> list[Moment]:
    """Merge overlapping clips into moments (a sweep over clips sorted by start time).

    Thirty viewers clipping the same play is one moment, not thirty. Without merging, a
    single viral moment would dominate recall and the metric would measure "did we find
    the one famous moment" instead of "how many distinct highlights did we find".

    Clips that only touch (one ends exactly where the next starts) stay separate.
    """
    moments: list[Moment] = []
    for clip in sorted(clips, key=lambda c: (c.start_s, c.end_s)):
        last = moments[-1] if moments else None
        if last is not None and clip.start_s < last.end_s:
            moments[-1] = Moment(
                last.start_s,
                max(last.end_s, clip.end_s),
                last.clip_count + 1,
                last.views + clip.view_count,
            )
        else:
            moments.append(Moment(clip.start_s, clip.end_s, 1, clip.view_count))
    return moments
