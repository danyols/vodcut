"""The matching rule: when does a predicted clip count as finding a ground-truth moment?

Rule: the two intervals overlap by at least ``min_overlap_frac`` (0.5) of the SHORTER one.

Why not IoU: IoU also punishes a length mismatch. A 30 s prediction that fully contains a
12 s viewer clip has IoU 0.4 and would fail a 0.5 threshold, although it plainly found the
moment. Whether we emitted 30 s where a viewer chose 12 s is not the question being asked.

Why "of the shorter" is not gameable here: every method, baselines included, emits windows
of the same fixed length, so no method can win by predicting longer windows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vodcut.core import Window
from vodcut.eval.ground_truth import Moment


def overlap_s(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the intersection of two half-open intervals; 0 if they do not overlap."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def matches(window: Window, moment: Moment, min_overlap_frac: float) -> bool:
    shared = overlap_s(window.start_s, window.end_s, moment.start_s, moment.end_s)
    shorter = min(window.duration_s, moment.duration_s)
    # The small tolerance keeps "exactly half" a match despite floating-point rounding.
    return shared > 0 and shared >= min_overlap_frac * shorter - 1e-9


@dataclass(frozen=True)
class MatchResult:
    hits: list[bool]  # per prediction, in rank order: did it match any moment?
    moments_hit: set[int]  # indices of the moments matched by at least one prediction


def match_predictions(
    predictions: Sequence[Window], moments: Sequence[Moment], min_overlap_frac: float
) -> MatchResult:
    """Match ranked predictions against moments.

    A prediction is a hit if it matches any moment (precision). A moment counts once
    however many predictions land on it (recall).
    """
    hits: list[bool] = []
    moments_hit: set[int] = set()
    for window in predictions:
        matched = [i for i, moment in enumerate(moments) if matches(window, moment, min_overlap_frac)]
        hits.append(bool(matched))
        moments_hit.update(matched)
    return MatchResult(hits, moments_hit)
