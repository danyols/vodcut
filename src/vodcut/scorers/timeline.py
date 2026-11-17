"""Timestamp math for putting events onto the shared timeline.

Bin i covers the half-open interval [i * hop_s, (i + 1) * hop_s).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vodcut.core import FloatArray

# Tolerance for float division: 3.0 / 0.1 is 29.999999999999996, which must count as 30.
_EPS = 1e-9


def n_bins(duration_s: float, hop_s: float) -> int:
    """Number of bins needed to cover ``duration_s``. A partial last bin still counts."""
    if hop_s <= 0:
        raise ValueError(f"hop_s must be positive, got {hop_s}")
    if duration_s < 0:
        raise ValueError(f"duration_s must not be negative, got {duration_s}")
    return math.ceil(duration_s / hop_s - _EPS)


def bin_counts(times_s: Sequence[float], duration_s: float, hop_s: float) -> FloatArray:
    """How many events fall in each bin. Events outside [0, duration_s) are dropped."""
    bins = n_bins(duration_s, hop_s)
    counts = np.zeros(bins, dtype=np.float64)
    if bins == 0 or len(times_s) == 0:
        return counts
    times = np.asarray(times_s, dtype=np.float64)
    times = times[(times >= 0) & (times < duration_s)]
    indices = np.floor(times / hop_s + _EPS).astype(np.int64)
    indices = indices[indices < bins]
    np.add.at(counts, indices, 1.0)  # add.at accumulates repeated indices; counts[idx] += 1 would not
    return counts


def shift_earlier(values: FloatArray, lag_s: float, hop_s: float, fill: float = 0.0) -> FloatArray:
    """Move a series ``lag_s`` earlier in time: out[i] = values[i + lag_bins].

    Used to backdate chat. Viewers type their reaction after the moment happens, so a
    chat spike at time t is evidence about what was on screen at about t - lag. The last
    ``lag_bins`` entries have no data to shift in and are set to ``fill``.
    """
    if lag_s < 0:
        raise ValueError(f"lag_s must not be negative, got {lag_s}")
    if hop_s <= 0:
        raise ValueError(f"hop_s must be positive, got {hop_s}")
    lag_bins = round(lag_s / hop_s)
    out = np.full(len(values), fill, dtype=np.float64)
    if lag_bins < len(values):
        out[: len(values) - lag_bins] = values[lag_bins:]
    return out
