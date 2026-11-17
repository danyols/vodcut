"""Evaluation metrics.

##########################################################################################
# `precision_at_k` is a TEMPORARY IMPLEMENTATION. STUDENT TASK 3, reserved for Dan.
# Do not "fix" it for him. `recall` is finished.
##########################################################################################

TODO(Dan): replace the body of `precision_at_k`.

Definition: of the top k predictions, the fraction that were hits.

    precision@k = (number of True values among the first k of `hits`) / k

The full specification is tests/student/test_precision_at_k_spec.py. The cases to get
right:
  - Fewer than k predictions were returned. The denominator is still k: the missing
    predictions count as wrong. (Why? What would dividing by len(hits) reward?)
  - No predictions at all: 0.0, not a division by zero.
  - k <= 0: raise ValueError("k must be positive").
  - Hits after position k do not count.

What the temporary version does: it is correct when at least k predictions exist, and
REFUSES (raises) otherwise. It never returns a wrong number, so results in EVAL.md
produced with it are valid; it just cannot evaluate a VOD where a method returned fewer
than k clips. The eval harness reports that case instead of hiding it.

Things to think about (interviewers ask):
  - Why precision@k and not plain precision? Why is k scaled to VOD length? (EVAL.md)
  - Precision here is a lower bound. Why? (Viewers do not clip every good moment.)
  - What does a random baseline score, and why must it sit next to every number?
"""

from __future__ import annotations

from collections.abc import Sequence

# The eval harness reads this flag and labels every result produced while it is True.
# TODO(Dan): delete this line when you replace the temporary implementation below.
TEMPORARY = True


def precision_at_k(hits: Sequence[bool], k: int) -> float:
    # TEMPORARY: handles only the ordinary case and refuses the rest. See the TODO above.
    if k <= 0 or len(hits) < k:
        raise ValueError(
            f"TEMPORARY precision_at_k needs at least k predictions (got {len(hits)}, k={k}); "
            "see the TODO in vodcut/eval/metrics.py"
        )
    return sum(1 for hit in hits[:k] if hit) / k


def recall(moments_hit: int, total_moments: int) -> float:
    """Fraction of ground-truth moments found by at least one prediction."""
    if total_moments <= 0:
        raise ValueError("recall is undefined with no ground-truth moments")
    return moments_hit / total_moments
