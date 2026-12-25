"""Student task 3: precision@k. Specification.

Implemented by Claude on 2026-12-24 at Dan's request, so these are ordinary tests now.
"""

from __future__ import annotations

import pytest

from vodcut.eval.metrics import precision_at_k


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
