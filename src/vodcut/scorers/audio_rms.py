"""Audio energy scorer: loud moments (shouting, laughter, explosions) relative to recent audio."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from vodcut.config import ScoringConfig
from vodcut.core import FloatArray, SignalSeries
from vodcut.scorers.normalize import rolling_robust_z

NAME = "audio_rms"
SILENCE_DBFS = -100.0  # floor, so digital silence is a number and not -infinity
SILENT_BELOW_DBFS = -90.0  # at or below this a bin is treated as digital silence
MIN_SCALE_DB = 1.0  # a change smaller than 1 dB is not a meaningful loudness change


def rms_dbfs(samples: npt.NDArray[np.int16]) -> float:
    """Root-mean-square level of 16-bit PCM, in dB relative to full scale (0 dBFS = max).

    RMS rather than peak because loudness is about sustained energy: one clipped sample
    has a huge peak but nobody hears it as loud. dB rather than linear because hearing is
    roughly logarithmic, so "twice as loud" is a fixed step at any level.
    """
    if len(samples) == 0:
        return SILENCE_DBFS
    # Convert before squaring: int16 * int16 overflows int16.
    scaled = samples.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(scaled * scaled)))
    if rms <= 0.0:
        return SILENCE_DBFS
    return max(20.0 * float(np.log10(rms)), SILENCE_DBFS)


def audio_rms_series(db_per_hop: FloatArray, cfg: ScoringConfig) -> SignalSeries:
    """z-score of per-hop loudness (one dBFS value per timeline bin) against its recent past."""
    z = rolling_robust_z(
        db_per_hop,
        window=cfg.baseline_bins,
        min_scale=MIN_SCALE_DB,
        min_periods=cfg.min_baseline_bins,
    )
    # Silence guard. Twitch mutes copyrighted audio and "starting soon" screens are silent.
    # While half or more of the baseline is digital silence, its median is the silence
    # floor and its MAD is 0, so ordinary audio coming back would score as an enormous
    # spike. "Louder than silence" is not a highlight: hold the score at 0 until the
    # baseline is mostly real audio again.
    z[silent_fraction_before(db_per_hop, cfg.baseline_bins) >= 0.5] = 0.0
    return SignalSeries(NAME, cfg.hop_s, z)


def silent_fraction_before(db_per_hop: FloatArray, window: int) -> FloatArray:
    """For each bin, the fraction of the (up to) ``window`` bins before it that are silent.

    Computed with a cumulative sum, so it is one pass however wide the window is.
    """
    silent = np.asarray(db_per_hop) <= SILENT_BELOW_DBFS
    before = np.concatenate([[0], np.cumsum(silent)])  # before[i] = silent bins in [0, i)
    index = np.arange(len(silent))
    start = np.maximum(index - window, 0)
    count = index - start
    return np.where(count > 0, (before[index] - before[start]) / np.maximum(count, 1), 0.0)
