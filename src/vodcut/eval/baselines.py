"""Random baseline: what does picking clips blindly score?

Every result is reported next to this. On a VOD where viewers clipped a third of the
runtime, random windows score about 0.33 precision, so a method scoring 0.4 there has
found almost nothing. The baseline is what makes a number mean something.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vodcut.core import Window
from vodcut.eval.ground_truth import Moment
from vodcut.eval.matching import match_predictions


def random_windows(duration_s: float, window_s: float, k: int, rng: np.random.Generator) -> list[Window]:
    """k non-overlapping windows of ``window_s``, uniformly at random, sorted by start.

    Non-overlapping because the real method's output is (NMS), so the comparison is like
    for like. The construction: the k windows use k * window_s seconds, leaving
    ``slack`` seconds of gaps. Draw k sorted points in [0, slack] for where the gaps
    fall, then push window i right by i * window_s. Every valid layout is equally likely,
    with no rejection loop.
    """
    slack = duration_s - k * window_s
    if k < 1 or slack < -1e-9:
        raise ValueError(f"{k} windows of {window_s}s do not fit in a {duration_s}s VOD")
    gaps = np.sort(rng.uniform(0.0, max(slack, 0.0), size=k))
    return [
        Window(float(gap + i * window_s), float(gap + (i + 1) * window_s), 0.0) for i, gap in enumerate(gaps)
    ]


@dataclass(frozen=True)
class BaselineStats:
    precision_mean: float
    precision_lo: float  # 2.5th percentile over trials
    precision_hi: float  # 97.5th percentile over trials
    recall_mean: float
    recall_lo: float
    recall_hi: float
    trials: int
    seed: int


def random_baseline(
    moments: Sequence[Moment],
    duration_s: float,
    window_s: float,
    k: int,
    trials: int = 1000,
    seed: int = 0,
    min_overlap_frac: float = 0.5,
) -> BaselineStats:
    """Mean and 95% range of precision@k and recall for random windows.

    Many trials, not one: a single random draw can get lucky, and the spread is what says
    whether a method's margin over random is real. Seeded so EVAL.md is reproducible.
    """
    if not moments:
        raise ValueError("random baseline is undefined with no ground-truth moments")
    rng = np.random.default_rng(seed)
    precisions = np.empty(trials)
    recalls = np.empty(trials)
    for trial in range(trials):
        result = match_predictions(random_windows(duration_s, window_s, k, rng), moments, min_overlap_frac)
        # Always exactly k predictions here, so this is precision@k by definition.
        precisions[trial] = sum(result.hits) / k
        recalls[trial] = len(result.moments_hit) / len(moments)
    return BaselineStats(
        precision_mean=float(precisions.mean()),
        precision_lo=float(np.percentile(precisions, 2.5)),
        precision_hi=float(np.percentile(precisions, 97.5)),
        recall_mean=float(recalls.mean()),
        recall_lo=float(np.percentile(recalls, 2.5)),
        recall_hi=float(np.percentile(recalls, 97.5)),
        trials=trials,
        seed=seed,
    )
