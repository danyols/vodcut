"""Fusion: several per-second signals in, a ranked list of candidate clips out.

signals --fuse--> one score per second --window_scores--> one score per possible clip
        --candidate_windows--> Windows --nms--> the best non-overlapping ones
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from vodcut.config import ScoringConfig
from vodcut.core import FloatArray, SignalSeries, Window
from vodcut.fusion.nms import nms


def fuse(signals: Sequence[SignalSeries], weights: Mapping[str, float], z_max: float) -> FloatArray:
    """Weighted average of the signals, each clipped to [0, z_max] first.

    Clipping below at 0: a signal being quieter than usual is not evidence against a
    highlight that another signal sees. Clipping above at z_max: one runaway signal (a
    chat raid scoring 200) must not outvote everything else.

    The weights are normalised over the signals actually present, so running without a
    chat log gives scores on the same scale as running with one.
    """
    if not signals:
        raise ValueError("fuse needs at least one signal")
    first = signals[0]
    total = np.zeros(len(first.values), dtype=np.float64)
    weight_sum = 0.0
    for signal in signals:
        if signal.name not in weights:
            raise ValueError(f"signal {signal.name!r} has no weight configured")
        if len(signal.values) != len(first.values):
            raise ValueError("all signals must have the same length")
        if not np.isclose(signal.hop_s, first.hop_s):
            raise ValueError("all signals must have the same hop")
        weight = weights[signal.name]
        if weight < 0:
            raise ValueError(f"weight for {signal.name!r} must not be negative")
        total += weight * np.clip(signal.values, 0.0, z_max)
        weight_sum += weight
    if weight_sum <= 0:
        raise ValueError("at least one signal needs a positive weight")
    return total / weight_sum


def peak_kernel(length: int, peak_position: float) -> FloatArray:
    """A triangle of weights over a clip, peaking ``peak_position`` of the way through.

    A plain average over the clip would score every window that contains a spike equally,
    wherever the spike falls, even at the very last frame. The triangle prefers the window
    that puts the spike at its peak. The peak sits past the middle because a highlight is
    build-up, then the moment, then a shorter reaction.
    """
    if length < 1:
        raise ValueError("length must be at least 1")
    if not 0 < peak_position < 1:
        raise ValueError("peak_position must be strictly between 0 and 1")
    centres = (np.arange(length) + 0.5) / length
    rising = centres / peak_position
    falling = (1.0 - centres) / (1.0 - peak_position)
    kernel = np.minimum(rising, falling)
    return np.asarray(kernel / kernel.sum(), dtype=np.float64)


def window_scores(fused: FloatArray, kernel: FloatArray) -> FloatArray:
    """scores[s] = score of the clip starting at bin s. Empty if no clip fits."""
    if len(fused) < len(kernel):
        return np.zeros(0, dtype=np.float64)
    return np.asarray(np.correlate(fused, kernel, mode="valid"), dtype=np.float64)


def candidate_windows(scores: FloatArray, hop_s: float, window_s: float) -> list[Window]:
    """One Window per start position with a positive score."""
    return [
        Window(float(index * hop_s), float(index * hop_s + window_s), float(scores[index]))
        for index in np.flatnonzero(scores > 0)
    ]


def rank_windows(
    signals: Sequence[SignalSeries],
    cfg: ScoringConfig,
    top_k: int | None = None,
    duration_s: float | None = None,
) -> list[Window]:
    """The whole fusion stage: best non-overlapping clips, strongest first.

    ``duration_s`` is the true length of the VOD. The timeline's last bin may be partial
    (a 40.4 s VOD has 41 bins), so without it the last window could end after the video.
    """
    fused = fuse(signals, cfg.weights, cfg.z_max)
    scores = window_scores(fused, peak_kernel(cfg.window_bins, cfg.peak_position))
    candidates = candidate_windows(scores, signals[0].hop_s, cfg.window_bins * signals[0].hop_s)
    if duration_s is not None:
        candidates = [
            Window(w.start_s, min(w.end_s, duration_s), w.score) for w in candidates if w.start_s < duration_s
        ]
    return nms(candidates, cfg.nms_iou, max_keep=top_k)
