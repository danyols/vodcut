"""Temporal non-max suppression: one clip per moment.

A highlight raises the score of every window that contains it, so the top-scoring windows
are all near-copies of each other, a second apart. NMS keeps the best and removes its
near-duplicates.

##########################################################################################
# `nms` below is a TEMPORARY IMPLEMENTATION. STUDENT TASK 2, reserved for Dan.
# Do not "fix" it for him. `temporal_iou` is finished and tested; use it.
##########################################################################################

TODO(Dan): replace the body of `nms` with greedy non-max suppression.

The algorithm (the full specification is tests/student/test_nms_spec.py):

    sort the candidates by score, best first
    kept = []
    for each candidate, best first:
        stop if max_keep is set and len(kept) == max_keep   (so max_keep=0 keeps nothing)
        if its IoU with every window in `kept` is <= iou_threshold:
            append it to `kept`
    return kept

What is wrong with the temporary version below: it ignores `iou_threshold` and rejects a
window that overlaps a kept one *at all*. That throws away a second, different moment
that happens to start a few seconds before the first clip ends.

Things to think about (interviewers ask):
  - Why compare against `kept` only, and not against windows that were suppressed?
  - What is the cost? With n candidates and k kept it is O(n log n + n*k). For an 8-hour
    VOD n is about 28,800 and k about 40.
  - Ties: sorted() is stable, so equal scores keep their input order. Is that fine?
  - This is the 1-D version of what object detectors do with bounding boxes.

When you are done: delete this banner, follow the steps at the top of the spec test file,
then re-run the eval and record before/after in EVAL.md (fusion changed).
"""

from __future__ import annotations

from collections.abc import Sequence

from vodcut.core import Window

# The eval harness reads this flag and labels every result produced while it is True.
# TODO(Dan): delete this line when you replace the temporary implementation below.
TEMPORARY = True


def temporal_iou(a: Window, b: Window) -> float:
    """Intersection over union of two time intervals: 0 = disjoint, 1 = identical."""
    intersection = min(a.end_s, b.end_s) - max(a.start_s, b.start_s)
    if intersection <= 0:
        return 0.0
    union = a.duration_s + b.duration_s - intersection
    return intersection / union


def nms(windows: Sequence[Window], iou_threshold: float, max_keep: int | None = None) -> list[Window]:
    # TEMPORARY: minimum-gap filter. Ignores iou_threshold. See the TODO above.
    kept: list[Window] = []
    for candidate in sorted(windows, key=lambda window: window.score, reverse=True):
        if max_keep is not None and len(kept) >= max_keep:
            break
        if all(temporal_iou(candidate, other) == 0.0 for other in kept):
            kept.append(candidate)
    return kept
