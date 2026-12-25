"""Offline scoring pipeline: a video file (plus optional chat) in, ranked clips out.

    probe -> load the inputs the active scorers need -> run scorers -> fuse -> rank

Each step runs inside timing.stage, so one run yields the per-stage timings that the CLI
prints, the job API will report, and the benchmarks will aggregate.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vodcut.config import ScoringConfig
from vodcut.core import FloatArray, SignalSeries, Window
from vodcut.fusion.fuse import rank_windows
from vodcut.ingest import media
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.base import Input, Scorer, VodContext
from vodcut.scorers.registry import DEFAULT_SCORERS
from vodcut.scorers.timeline import n_bins
from vodcut.timing import StageTiming, stage

logger = logging.getLogger("vodcut.pipeline")


def fit_length(values: FloatArray, length: int) -> FloatArray:
    """Truncate or pad ``values`` to exactly ``length`` bins.

    The audio track and the container rarely have exactly the same duration, so a decoded
    series can be a bin short or long. Padding repeats the last value, because padding
    with zeros would look like a sudden change at the end of the VOD.
    """
    if len(values) >= length:
        return np.asarray(values[:length], dtype=np.float64)
    if len(values) == 0:
        return np.zeros(length, dtype=np.float64)
    return np.concatenate([values, np.full(length - len(values), values[-1])])


def clips_for_duration(duration_s: float, per_hour: float) -> int:
    """How many clips to return: ``per_hour`` for each hour of VOD, rounded up, at least 1.

    Scaling with length is what makes results comparable between a 2-hour and an 8-hour
    VOD (see EVAL.md for why this is also the k in precision@k).
    """
    return max(1, math.ceil(duration_s / 3600.0 * per_hour - 1e-9))


def check_weights(scorers: Sequence[Scorer], cfg: ScoringConfig) -> None:
    """Reject weights for signals that do not exist.

    Without this a typo ("audo_rms") is silently ignored. And because a ``weights`` table
    in the config replaces the defaults as a whole, the misspelt signal would simply be
    switched off, with nothing to say so.
    """
    known = {scorer.name for scorer in scorers}
    unknown = sorted(set(cfg.weights) - known)
    if unknown:
        raise ValueError(f"unknown signal name(s) in weights: {unknown}; valid names are {sorted(known)}")


def active_scorers(
    scorers: Sequence[Scorer], cfg: ScoringConfig, available: frozenset[Input]
) -> list[Scorer]:
    """Scorers that will actually run: positive weight, and every input they need exists.

    ``available`` is what this VOD can provide: no chat log means no "chat", a file with
    no audio track means no "audio". Setting a weight to 0 also skips that signal's
    decode, which is how the single-signal ablations in the eval run quickly.
    """
    return [
        scorer for scorer in scorers if cfg.weights.get(scorer.name, 0.0) > 0 and scorer.needs <= available
    ]


def run_scorers(scorers: Sequence[Scorer], ctx: VodContext) -> list[SignalSeries]:
    return [scorer.score(ctx) for scorer in scorers]


@dataclass(frozen=True)
class ScoreResult:
    duration_s: float
    signals: list[SignalSeries]
    windows: list[Window]
    timings: list[StageTiming] = field(default_factory=list)


def load_vod(
    video: Path,
    chat: Sequence[ChatMessage] | None,
    cfg: ScoringConfig,
    scorers: Sequence[Scorer] = DEFAULT_SCORERS,
    timings: list[StageTiming] | None = None,
    job_id: str | None = None,
) -> tuple[VodContext, list[Scorer]]:
    """Decode what the active scorers need. Returns their inputs, and which scorers can run."""
    check_weights(scorers, cfg)

    with stage("probe", sink=timings, job_id=job_id):
        info = media.probe(video)
    duration_s = info.duration_s
    bins = n_bins(duration_s, cfg.hop_s)
    if bins < cfg.window_bins:
        raise ValueError(
            f"the video is {duration_s:.1f}s long, shorter than one clip (window_s = {cfg.window_s}s)"
        )

    # What this VOD can provide. An empty chat log counts as no chat: an all-zero chat
    # signal would still take its share of the weights and shrink every score.
    available: set[Input] = set()
    if info.has_audio:
        available.add("audio")
    if info.has_video:
        available.add("scene")
    if chat:
        available.add("chat")
    active = active_scorers(scorers, cfg, frozenset(available))
    wanted = [s.name for s in scorers if cfg.weights.get(s.name, 0.0) > 0]
    skipped = sorted(set(wanted) - {s.name for s in active})
    if skipped:
        logger.warning("skipping signals whose input is missing from this VOD: %s", ", ".join(skipped))
    if not active:
        raise ValueError(
            "no signal can run on this input: "
            f"weighted signals {wanted}, available inputs {sorted(available)}"
        )
    needed: set[Input] = set().union(*(scorer.needs for scorer in active))

    audio_db: FloatArray | None = None
    if "audio" in needed:
        with stage("decode_audio", sink=timings, job_id=job_id):
            audio_db = fit_length(media.decode_audio_db(video, cfg.hop_s), bins)

    frames: list[tuple[float, float]] | None = None
    if "scene" in needed:
        with stage("decode_scene", sink=timings, job_id=job_id):
            frames = media.scene_frames(video, cfg.scene_fps)

    ctx = VodContext(
        duration_s=duration_s,
        cfg=cfg,
        audio_db=audio_db,
        scene_frames=frames,
        chat=chat if "chat" in needed else None,
    )
    return ctx, active


def score_vod(
    video: Path,
    chat: Sequence[ChatMessage] | None,
    cfg: ScoringConfig,
    top_k: int | None = None,
    scorers: Sequence[Scorer] = DEFAULT_SCORERS,
    job_id: str | None = None,
) -> ScoreResult:
    timings: list[StageTiming] = []

    ctx, active = load_vod(video, chat, cfg, scorers, timings, job_id)
    with stage("scoring", sink=timings, job_id=job_id):
        signals = run_scorers(active, ctx)
    with stage("fusion", sink=timings, job_id=job_id):
        if top_k is None:
            top_k = clips_for_duration(ctx.duration_s, cfg.clips_per_hour)
        windows = rank_windows(signals, cfg, top_k=top_k, duration_s=ctx.duration_s)
    return ScoreResult(duration_s=ctx.duration_s, signals=signals, windows=windows, timings=timings)
