"""STUDENT TASK 2 (Dan): temporal non-max suppression. Specification.

The file to edit is src/vodcut/fusion/nms.py. Read the TODO there first.

These tests describe what real NMS must do and the temporary min-gap filter does not.
They are marked as expected failures so the suite stays green until you start.

HOW TO WORK ON THIS
  1. Delete the `pytestmark = ...` line below. The tests now fail for real.
  2. Run:  uv run pytest tests/student/test_nms_spec.py -x
  3. Make them pass one at a time. Also keep tests/unit/test_fusion.py passing.

If you implement NMS but forget step 1, the suite fails with "XPASS(strict)".
That is deliberate: it means "these pass now, remove the marker".

Afterwards: NMS changes which windows the pipeline returns, so the eval must be re-run
and the before/after recorded in EVAL.md (see CLAUDE.md).
"""

from __future__ import annotations

import pytest

from vodcut.core import Window
from vodcut.fusion.nms import nms

pytestmark = [
    pytest.mark.student,
    pytest.mark.xfail(strict=True, reason="student task: nms uses a TEMPORARY implementation"),
]


def test_slightly_overlapping_windows_are_both_kept() -> None:
    """IoU = 10 / 50 = 0.2, below the 0.3 threshold: these are two different moments."""
    a, b = Window(0, 30, 2.0), Window(20, 50, 1.0)
    assert nms([a, b], iou_threshold=0.3) == [a, b]


def test_a_chain_of_slight_overlaps_survives() -> None:
    a, b, c = Window(0, 30, 3.0), Window(20, 50, 2.0), Window(40, 70, 1.0)
    assert nms([c, a, b], iou_threshold=0.3) == [a, b, c]


def test_a_suppressed_window_cannot_suppress_others() -> None:
    """B loses to A. C overlaps B heavily but A only slightly, so C must survive.

    Compare each candidate only against windows already KEPT.
    """
    a = Window(0, 30, 3.0)
    b = Window(10, 40, 2.0)  # IoU with A = 20/40 = 0.5  -> suppressed
    c = Window(25, 55, 1.0)  # IoU with A = 5/55 = 0.09 -> kept; IoU with B = 15/45 = 0.33
    assert nms([a, b, c], iou_threshold=0.3) == [a, c]


def test_windows_of_different_lengths() -> None:
    """A short window inside a long one: IoU = 10/60 = 0.17, kept at threshold 0.3."""
    long, short = Window(0, 60, 2.0), Window(20, 30, 1.0)
    assert nms([short, long], iou_threshold=0.3) == [long, short]


def test_max_keep_counts_kept_windows_only() -> None:
    a = Window(0, 30, 4.0)
    b = Window(5, 35, 3.0)  # suppressed by A, must not use up a slot
    c = Window(20, 50, 2.0)  # IoU with A = 0.2 -> kept
    d = Window(100, 130, 1.0)
    assert nms([a, b, c, d], iou_threshold=0.3, max_keep=2) == [a, c]
