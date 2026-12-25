"""Evaluation metrics. Why these, and why k scales with VOD length: see EVAL.md."""

from __future__ import annotations

from collections.abc import Sequence


def precision_at_k(hits: Sequence[bool], k: int) -> float:
    """Of the top k predictions, the fraction that were hits.

    ``hits`` is in rank order; anything after position k is ignored. The denominator is
    always k, so predictions that were not returned count as wrong. Dividing by the number
    returned instead would reward a method for returning one safe clip and stopping.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for hit in hits[:k] if hit) / k


def recall(moments_hit: int, total_moments: int) -> float:
    """Fraction of ground-truth moments found by at least one prediction."""
    if total_moments <= 0:
        raise ValueError("recall is undefined with no ground-truth moments")
    return moments_hit / total_moments
