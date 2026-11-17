"""Offline scoring pipeline: a video file (plus optional chat) in, ranked clips out.

    probe -> load the inputs the active scorers need -> run scorers -> fuse -> rank

Each step runs inside timing.stage, so one run yields the per-stage timings that the CLI
prints, the job API will report, and the benchmarks will aggregate.
"""

from __future__ import annotations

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


def active_scorers(scorers: Sequence[Scorer], cfg: ScoringConfig, have_chat: bool) -> list[Scorer]:
    """Scorers that will actually run: positive weight, and their inputs can exist.

    Setting a weight to 0 therefore also skips that signal's decode, which is how the
    single-signal ablations in the eval run quickly.
    """
    return [
        scorer
        for scorer in scorers
        if cfg.weights.get(scorer.name, 0.0) > 0 and (have_chat or "chat" not in scorer.needs)
    ]


def run_scorers(scorers: Sequence[Scorer], ctx: VodContext) -> list[SignalSeries]:
    return [scorer.score(ctx) for scorer in scorers]


@dataclass(frozen=True)
class ScoreResult:
    duration_s: float
    signals: list[SignalSeries]
    windows: list[Window]
    timings: list[StageTiming] = field(default_factory=list)


def score_vod(
    video: Path,
    chat: Sequence[ChatMessage] | None,
    cfg: ScoringConfig,
    top_k: int | None = None,
    scorers: Sequence[Scorer] = DEFAULT_SCORERS,
    job_id: str | None = None,
) -> ScoreResult:
    timings: list[StageTiming] = []

    with stage("probe", sink=timings, job_id=job_id):
        duration_s = media.probe_duration(video)
    bins = n_bins(duration_s, cfg.hop_s)

    active = active_scorers(scorers, cfg, have_chat=chat is not None)
    if not active:
        raise ValueError("no scorer is active: check the weights, and whether a chat log is needed")
    needed: set[Input] = set().union(*(scorer.needs for scorer in active))

    audio_db: FloatArray | None = None
    if "audio" in needed:
        with stage("decode_audio", sink=timings, job_id=job_id):
            audio_db = fit_length(media.decode_audio_db(video, cfg.hop_s), bins)

    frames: list[tuple[float, float]] | None = None
    if "scene" in needed:
        with stage("decode_scene", sink=timings, job_id=job_id):
            frames = media.scene_frames(video, cfg.scene_fps)

    ctx = VodContext(duration_s=duration_s, cfg=cfg, audio_db=audio_db, scene_frames=frames, chat=chat)
    with stage("scoring", sink=timings, job_id=job_id):
        signals = run_scorers(active, ctx)
    with stage("fusion", sink=timings, job_id=job_id):
        if top_k is None:
            top_k = clips_for_duration(duration_s, cfg.clips_per_hour)
        windows = rank_windows(signals, cfg, top_k=top_k)
    return ScoreResult(duration_s=duration_s, signals=signals, windows=windows, timings=timings)
