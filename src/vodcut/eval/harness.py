"""Evaluate one VOD: every method against the same ground truth, with the same k.

Methods compared, always together:
  * fusion          the configured weights over all signals
  * <signal> only   each signal alone (the ablations: is each signal pulling its weight?)
  * random          k random windows, mean and 95% range over many trials

The rules (matching, k, eligibility) are documented and justified in EVAL.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vodcut.config import ScoringConfig
from vodcut.core import SignalSeries, Window
from vodcut.eval import metrics
from vodcut.eval.baselines import BaselineStats, random_baseline
from vodcut.eval.ground_truth import Clip, Moment, merge_moments
from vodcut.eval.matching import match_predictions
from vodcut.fusion import nms as nms_module
from vodcut.fusion.fuse import rank_windows
from vodcut.pipeline import clips_for_duration
from vodcut.scorers import chat_rate

MIN_USABLE_CLIPS = 20  # below this a VOD's numbers are too noisy to report as results
MIN_OVERLAP_FRAC = 0.5


@dataclass(frozen=True)
class MethodResult:
    method: str
    predictions: int  # how many clips the method returned (at most k)
    precision: float
    recall: float


@dataclass(frozen=True)
class VodEval:
    video_id: str
    duration_s: float
    k: int
    window_s: float
    usable_clips: int
    moments: int
    covered_frac: float  # share of the VOD inside any moment: what makes random score well
    longest_moment_s: float
    dropped: dict[str, int]
    eligible: bool
    methods: list[MethodResult]
    random: BaselineStats


def temporary_components() -> list[str]:
    """Which of Dan's reserved pieces are still stand-ins.

    Each stand-in module carries ``TEMPORARY = True`` until it is replaced. Results
    produced while any of them is temporary are labelled in the run record and in EVAL.md.
    """
    flags = {
        "chat_rate scorer": getattr(chat_rate, "TEMPORARY", False),
        "nms": getattr(nms_module, "TEMPORARY", False),
    }
    return [name for name, temporary in flags.items() if temporary]


def _score_method(
    name: str, predictions: Sequence[Window], moments: Sequence[Moment], k: int
) -> MethodResult:
    result = match_predictions(predictions, moments, MIN_OVERLAP_FRAC)
    return MethodResult(
        method=name,
        predictions=len(predictions),
        precision=metrics.precision_at_k(result.hits, k),
        recall=metrics.recall(len(result.moments_hit), len(moments)),
    )


def evaluate_methods(
    signals: Sequence[SignalSeries],
    moments: Sequence[Moment],
    k: int,
    duration_s: float,
    cfg: ScoringConfig,
) -> list[MethodResult]:
    """Fusion with the configured weights, then each weighted signal alone."""
    weighted = [s for s in signals if cfg.weights.get(s.name, 0.0) > 0]
    methods = [_score_method("fusion", rank_windows(weighted, cfg, k, duration_s), moments, k)]
    for one in weighted:
        alone = cfg.model_copy(update={"weights": {one.name: 1.0}})
        methods.append(
            _score_method(f"{one.name} only", rank_windows([one], alone, k, duration_s), moments, k)
        )
    return methods


def evaluate_vod(
    video_id: str,
    signals: Sequence[SignalSeries],
    clips: Sequence[Clip],
    duration_s: float,
    cfg: ScoringConfig,
    dropped: Mapping[str, int],
    trials: int = 1000,
    seed: int = 0,
) -> VodEval:
    if not clips:
        raise ValueError(f"VOD {video_id} has no usable clips to evaluate against")
    moments = merge_moments(clips)
    k = clips_for_duration(duration_s, cfg.clips_per_hour)
    window_s = cfg.window_bins * cfg.hop_s  # what fusion really emits, so random must too

    methods = evaluate_methods(signals, moments, k, duration_s, cfg)

    return VodEval(
        video_id=video_id,
        duration_s=duration_s,
        k=k,
        window_s=window_s,
        usable_clips=len(clips),
        moments=len(moments),
        covered_frac=sum(moment.duration_s for moment in moments) / duration_s,
        longest_moment_s=max(moment.duration_s for moment in moments),
        dropped=dict(dropped),
        eligible=len(clips) >= MIN_USABLE_CLIPS,
        methods=methods,
        random=random_baseline(moments, duration_s, window_s, k, trials, seed, MIN_OVERLAP_FRAC),
    )
