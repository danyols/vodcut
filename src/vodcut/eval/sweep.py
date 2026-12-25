"""The chat-lag sweep: score the same VOD with several lags, everything else fixed.

The lag only moves the chat signals, so the video is decoded and its signals are computed
once, and each lag costs a re-run of the chat scorers and fusion.

A sweep is tuning, so it is only ever run on dev VODs.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

from vodcut.eval.baselines import BaselineStats, random_baseline
from vodcut.eval.ground_truth import Clip, merge_moments
from vodcut.eval.harness import MIN_OVERLAP_FRAC, MIN_USABLE_CLIPS, evaluate_methods
from vodcut.pipeline import clips_for_duration
from vodcut.scorers.base import Scorer, VodContext


@dataclass(frozen=True)
class LagRow:
    lag_s: float
    method: str
    predictions: int
    precision: float
    recall: float


@dataclass(frozen=True)
class VodSweep:
    video_id: str
    duration_s: float
    k: int
    usable_clips: int
    moments: int
    eligible: bool
    rows: list[LagRow]
    random: BaselineStats


def parse_lags(text: str) -> list[float]:
    """Comma-separated seconds, e.g. "0,5,10"."""
    try:
        lags = sorted(float(part) for part in text.split(","))
    except ValueError as exc:
        raise ValueError(f"lags must be comma-separated seconds, got {text!r}") from exc
    if len(set(lags)) != len(lags) or not all(math.isfinite(lag) and lag >= 0 for lag in lags):
        raise ValueError(f"lags must be distinct and not negative, got {text!r}")
    return lags


def sweep_vod(
    video_id: str, ctx: VodContext, active: Sequence[Scorer], clips: Sequence[Clip], lags: Sequence[float]
) -> VodSweep:
    moments = merge_moments(clips)
    k = clips_for_duration(ctx.duration_s, ctx.cfg.clips_per_hour)
    chat_scorers = [scorer for scorer in active if "chat" in scorer.needs]
    if not chat_scorers:
        raise ValueError(f"VOD {video_id} has no chat signal to sweep")
    fixed = [scorer.score(ctx) for scorer in active if "chat" not in scorer.needs]
    swept = {"fusion", *(f"{scorer.name} only" for scorer in chat_scorers)}

    rows: list[LagRow] = []
    for lag_s in lags:
        cfg = ctx.cfg.model_copy(update={"chat_lag_s": lag_s})
        shifted = dataclasses.replace(ctx, cfg=cfg)
        signals = [*fixed, *(scorer.score(shifted) for scorer in chat_scorers)]
        rows += [
            LagRow(lag_s, result.method, result.predictions, result.precision, result.recall)
            for result in evaluate_methods(signals, moments, k, ctx.duration_s, cfg)
            if result.method in swept
        ]
    return VodSweep(
        video_id=video_id,
        duration_s=ctx.duration_s,
        k=k,
        usable_clips=len(clips),
        moments=len(moments),
        eligible=len(clips) >= MIN_USABLE_CLIPS,
        rows=rows,
        random=random_baseline(
            moments,
            ctx.duration_s,
            ctx.cfg.window_bins * ctx.cfg.hop_s,
            k,
            min_overlap_frac=MIN_OVERLAP_FRAC,
        ),
    )
