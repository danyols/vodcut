"""STUDENT TASK 3 (Dan): precision@k. Specification.

The file to edit is src/vodcut/eval/metrics.py. Read the TODO there first.

These tests describe what the real metric must do and the temporary one does not. They
are marked as expected failures so the suite stays green until you start.

HOW TO WORK ON THIS
  1. Delete the `pytestmark = ...` line below. The tests now fail for real.
  2. Run:  uv run pytest tests/student/test_precision_at_k_spec.py -x
  3. Make them pass one at a time. Also keep tests/unit/test_eval_logic.py passing.

If you implement it but forget step 1, the suite fails with "XPASS(strict)".
That is deliberate: it means "these pass now, remove the marker".

Afterwards: re-run the eval and record before/after in EVAL.md (see CLAUDE.md). The
numbers for VODs the temporary version could handle should not change; say so there.
"""

from __future__ import annotations

import pytest

from vodcut.eval.metrics import precision_at_k

pytestmark = [
    pytest.mark.student,
    pytest.mark.xfail(strict=True, reason="student task: precision_at_k is a TEMPORARY implementation"),
]


def test_fewer_than_k_predictions_still_divides_by_k() -> None:
    """Asked for 5 clips, returned 2, both right: that is 2/5, not 2/2.

    Dividing by the number returned would reward a system for returning less.
    """
    assert precision_at_k([True, True], k=5) == pytest.approx(0.4)


def test_no_predictions_scores_zero() -> None:
    assert precision_at_k([], k=5) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        precision_at_k([True, False], k=k)
