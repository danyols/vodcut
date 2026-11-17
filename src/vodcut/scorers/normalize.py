"""Rolling robust z-score: "how unusual is this second compared with the recent past?"

Why not a fixed threshold: a loud streamer and a quiet one, or a 200-viewer chat and a
20,000-viewer chat, sit at completely different levels. Only the deviation from that
stream's own recent normal is comparable.

Why median and MAD instead of mean and standard deviation: the spikes we are looking for
are outliers, and outliers drag the mean and inflate the standard deviation, so a big
spike would hide the next one. The median and the median absolute deviation (MAD) barely
move when a few samples go wild.

Why the baseline is the past only: a score that never looks ahead means the same code
would work on a live stream, and no moment's score depends on what happened after it.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from vodcut.core import FloatArray

# For normally distributed data, sigma ~= 1.4826 * MAD. Scaling by it makes the result
# read like an ordinary z-score ("3" means roughly three standard deviations).
MAD_TO_SIGMA = 1.4826


def rolling_robust_z(
    values: FloatArray,
    window: int,
    min_scale: float,
    min_periods: int = 1,
    block_rows: int = 4096,
) -> FloatArray:
    """z[i] = (values[i] - median(past)) / max(1.4826 * MAD(past), min_scale).

    ``past`` is the ``window`` samples before i, not including i. Where fewer than
    ``min_periods`` past samples exist, z is 0.

    ``min_scale`` is a floor on the scale, in the units of ``values``. Without it a
    perfectly flat baseline (MAD = 0) would turn any change at all into an infinite score.

    ``block_rows`` only bounds memory: the work is done on blocks of that many rows, each
    a (rows x window) matrix, instead of one matrix for the whole VOD.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if min_scale <= 0:
        raise ValueError("min_scale must be positive")
    if not 1 <= min_periods <= window:
        raise ValueError("min_periods must be between 1 and window")
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")

    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n <= min_periods:
        return out

    # Row i of `past` is values[i-window : i], left-padded with NaN where the VOD has not
    # started yet. sliding_window_view makes this a view: no copy until a block is used.
    padded = np.concatenate([np.full(window, np.nan), values])
    past = sliding_window_view(padded, window)[:n]

    for start in range(min_periods, n, block_rows):  # rows before min_periods stay 0
        stop = min(start + block_rows, n)
        block = past[start:stop]
        # Only the first `window` rows contain NaN padding. Past them, plain median is
        # exact and much faster: nanmedian falls back to a slow per-row path on wide rows.
        middle = np.median if start >= window else np.nanmedian
        median = middle(block, axis=1)
        mad = middle(np.abs(block - median[:, None]), axis=1)
        scale = np.maximum(MAD_TO_SIGMA * mad, min_scale)
        out[start:stop] = (values[start:stop] - median) / scale
    return out
