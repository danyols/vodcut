"""Which clips of a VOD to render: the ranked windows, minus those with nothing to see."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from vodcut.config import RenderConfig, ScoringConfig
from vodcut.core import Window
from vodcut.ingest import media
from vodcut.ingest.chat import ChatMessage
from vodcut.pipeline import clips_for_duration, score_vod
from vodcut.render.render import pick_visible
from vodcut.timing import StageTiming, stage


def choose_windows(
    video: Path,
    chat: Sequence[ChatMessage] | None,
    scoring: ScoringConfig,
    render: RenderConfig,
    top_k: int | None,
    timings: list[StageTiming] | None = None,
    job_id: str | None = None,
) -> tuple[list[Window], list[Window]]:
    """Score a VOD. Returns the windows to render, best first, and the dark ones skipped."""
    if top_k is None:
        top_k = clips_for_duration(media.probe_duration(video), scoring.clips_per_hour)
    # Twice as many as wanted, so that dark ones can be replaced by the next best.
    result = score_vod(video, chat, scoring, top_k=2 * top_k, job_id=job_id)
    if timings is not None:
        timings += result.timings
    with stage("check_picture", sink=timings, job_id=job_id):
        return pick_visible(
            result.windows,
            lambda w: media.clip_dark_frac(video, w.start_s, w.end_s),
            top_k,
            render.max_dark_frac,
        )
