"""Scorer plumbing and pipeline helpers, on hand-built data. No ffmpeg needed."""

from __future__ import annotations

import numpy as np
import pytest

from vodcut.config import DEFAULT_WEIGHTS, ScoringConfig
from vodcut.ingest.chat import ChatMessage
from vodcut.pipeline import active_scorers, clips_for_duration, fit_length, run_scorers
from vodcut.scorers.base import Input, VodContext
from vodcut.scorers.registry import DEFAULT_SCORERS
from vodcut.scorers.scene_change import scene_change_series

CFG = ScoringConfig(baseline_window_s=20.0, min_baseline_s=5.0, chat_lag_s=0.0)


# --- fit_length -----------------------------------------------------------------------


def test_fit_length_truncates() -> None:
    np.testing.assert_array_equal(fit_length(np.array([1.0, 2.0, 3.0]), 2), [1.0, 2.0])


def test_fit_length_pads_by_repeating_the_last_value() -> None:
    """Padding with 0 would look like a sudden change; repeating the edge is neutral."""
    np.testing.assert_array_equal(fit_length(np.array([1.0, 2.0]), 4), [1.0, 2.0, 2.0, 2.0])


def test_fit_length_of_nothing_is_zeros() -> None:
    np.testing.assert_array_equal(fit_length(np.array([]), 2), [0.0, 0.0])


# --- clips per hour -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [(3600.0, 5), (7200.0, 10), (3601.0, 6), (30.0, 1), (0.0, 1)],
)
def test_clips_for_duration_scales_with_length_and_rounds_up(duration_s: float, expected: int) -> None:
    assert clips_for_duration(duration_s, per_hour=5.0) == expected


# --- scene scorer ---------------------------------------------------------------------


def test_scene_series_peaks_where_cuts_cluster() -> None:
    frames = [(t / 2, 0.01) for t in range(120)]  # 60 s at 2 fps, nothing happening
    frames += [(40.0, 0.9), (41.0, 0.8), (42.0, 0.95)]  # three hard cuts
    series = scene_change_series(frames, duration_s=60.0, cfg=CFG)
    assert series.name == "scene_change"
    assert series.values.shape == (60,)
    # The 10-bin window around bin i covers i-4 .. i+5, so bins 37..44 each see all three
    # cuts (40, 41, 42). Exact bounds, so an off-centre window would fail this test.
    peak = np.flatnonzero(series.values == series.values.max())
    assert (int(peak[0]), int(peak[-1])) == (37, 44)
    assert series.values.max() == 3.0
    assert np.all(series.values[:30] == 0.0)


def test_scene_series_ignores_scores_below_the_threshold() -> None:
    frames = [(float(t), 0.2) for t in range(60)]
    assert np.all(scene_change_series(frames, duration_s=60.0, cfg=CFG).values == 0.0)


# --- scorer selection -----------------------------------------------------------------


def context(*, audio: bool = True, scene: bool = True, chat: bool = True) -> VodContext:
    return VodContext(
        duration_s=60.0,
        cfg=CFG,
        audio_db=np.full(60, -30.0) if audio else None,
        scene_frames=[(float(t), 0.0) for t in range(60)] if scene else None,
        chat=[ChatMessage(float(t), f"u{t}", "hi") for t in range(60)] if chat else None,
    )


def test_default_scorers_cover_the_four_signals() -> None:
    assert [s.name for s in DEFAULT_SCORERS] == ["audio_rms", "chat_rate", "keyword_burst", "scene_change"]


def test_every_default_scorer_has_a_default_weight() -> None:
    assert {s.name for s in DEFAULT_SCORERS} == set(ScoringConfig().weights)


def test_active_scorers_drops_zero_weight_signals() -> None:
    """This is how ablations work, and it also skips the decode a disabled signal needs."""
    cfg = CFG.model_copy(update={"weights": {"audio_rms": 1.0, "chat_rate": 0.0}})
    active = active_scorers(DEFAULT_SCORERS, cfg, available=frozenset({"audio", "scene", "chat"}))
    assert [s.name for s in active] == ["audio_rms"]


def test_active_scorers_drops_chat_signals_without_a_chat_log() -> None:
    active = active_scorers(
        DEFAULT_SCORERS,
        ScoringConfig(weights={**DEFAULT_WEIGHTS, "scene_change": 0.5}),
        available=frozenset({"audio", "scene"}),
    )
    assert [s.name for s in active] == ["audio_rms", "scene_change"]


def test_run_scorers_returns_aligned_series() -> None:
    signals = run_scorers(DEFAULT_SCORERS, context())
    assert [s.name for s in signals] == ["audio_rms", "chat_rate", "keyword_burst", "scene_change"]
    assert {len(s.values) for s in signals} == {60}
    assert {s.hop_s for s in signals} == {1.0}


def test_run_scorers_fails_loudly_if_an_input_was_not_loaded() -> None:
    with pytest.raises(ValueError, match="audio"):
        run_scorers(DEFAULT_SCORERS, context(audio=False))


def test_by_default_the_picture_is_not_decoded_for_scoring() -> None:
    everything: frozenset[Input] = frozenset({"audio", "chat", "scene"})
    active = active_scorers(DEFAULT_SCORERS, ScoringConfig(), everything)
    assert "scene" not in set().union(*(scorer.needs for scorer in active))
