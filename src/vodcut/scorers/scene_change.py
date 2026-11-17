"""Scene-change scorer: bursts of hard cuts (replays, kill-cams, montage edits).

ffmpeg's scene score for a frame is roughly "how different is this frame from the last
one", from 0 to 1. A score above the threshold is counted as a cut. One cut means little;
several close together means the picture is being edited or is changing violently, so the
signal is the number of cuts in a short centred window, z-scored like every other signal.

This is expected to be the weakest signal: plenty of highlights have no cut at all. The
ablation table in EVAL.md is what decides whether it earns its weight.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vodcut.config import ScoringConfig
from vodcut.core import SignalSeries
from vodcut.scorers.normalize import rolling_robust_z
from vodcut.scorers.timeline import bin_counts

NAME = "scene_change"
MIN_SCALE_CUTS = 1.0


def scene_change_series(
    frames: Sequence[tuple[float, float]], duration_s: float, cfg: ScoringConfig
) -> SignalSeries:
    """``frames`` is (time_s, scene_score) per sampled frame."""
    cut_times = [time_s for time_s, score in frames if score >= cfg.scene_threshold]
    cuts = bin_counts(cut_times, duration_s, cfg.hop_s)
    rate_bins = max(1, round(cfg.scene_rate_window_s / cfg.hop_s))
    # Centred moving sum: cuts in the window around each bin. Sliced out of the "full"
    # convolution by hand, because mode="same" returns the length of the LONGER input,
    # which is the kernel when the video is shorter than the window.
    full = np.convolve(cuts, np.ones(rate_bins), mode="full")
    rate = full[rate_bins // 2 : rate_bins // 2 + len(cuts)]
    z = rolling_robust_z(
        np.asarray(rate, dtype=np.float64),
        window=cfg.baseline_bins,
        min_scale=MIN_SCALE_CUTS,
        min_periods=cfg.min_baseline_bins,
    )
    return SignalSeries(NAME, cfg.hop_s, z)
