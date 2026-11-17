from __future__ import annotations

import numpy as np
import pytest

from vodcut.config import ScoringConfig
from vodcut.core import SignalSeries, Window
from vodcut.fusion.fuse import candidate_windows, fuse, peak_kernel, rank_windows, window_scores
from vodcut.fusion.nms import nms, temporal_iou


def series(name: str, values: list[float], hop_s: float = 1.0) -> SignalSeries:
    return SignalSeries(name, hop_s, np.array(values, dtype=float))


# --- fuse -----------------------------------------------------------------------------


def test_fuse_is_a_weighted_average() -> None:
    fused = fuse([series("a", [2.0, 0.0]), series("b", [4.0, 8.0])], {"a": 1.0, "b": 3.0}, z_max=100.0)
    np.testing.assert_allclose(fused, [(2 + 12) / 4, 24 / 4])


def test_fuse_ignores_negative_scores() -> None:
    """A quieter-than-usual moment is not evidence against a highlight in another signal."""
    fused = fuse([series("a", [-5.0]), series("b", [4.0])], {"a": 1.0, "b": 1.0}, z_max=100.0)
    np.testing.assert_allclose(fused, [2.0])


def test_fuse_clips_runaway_scores() -> None:
    fused = fuse([series("a", [1000.0]), series("b", [0.0])], {"a": 1.0, "b": 1.0}, z_max=8.0)
    np.testing.assert_allclose(fused, [4.0])


def test_fuse_weights_are_renormalised_over_the_signals_present() -> None:
    """Dropping chat (no chat log) must not halve every score."""
    weights = {"a": 1.0, "b": 1.0}
    alone = fuse([series("a", [6.0])], weights, z_max=100.0)
    np.testing.assert_allclose(alone, [6.0])


def test_fuse_zero_weight_removes_a_signal() -> None:
    fused = fuse([series("a", [6.0]), series("b", [100.0])], {"a": 1.0, "b": 0.0}, z_max=1000.0)
    np.testing.assert_allclose(fused, [6.0])


def test_fuse_rejects_a_signal_with_no_configured_weight() -> None:
    with pytest.raises(ValueError, match="no weight"):
        fuse([series("typo", [1.0])], {"a": 1.0}, z_max=8.0)


def test_fuse_rejects_mismatched_timelines() -> None:
    with pytest.raises(ValueError, match="same length"):
        fuse([series("a", [1.0, 2.0]), series("b", [1.0])], {"a": 1.0, "b": 1.0}, z_max=8.0)
    with pytest.raises(ValueError, match="same hop"):
        fuse([series("a", [1.0]), series("b", [1.0], hop_s=0.5)], {"a": 1.0, "b": 1.0}, z_max=8.0)


@pytest.mark.parametrize("weights", [{"a": 0.0}, {"a": -1.0}])
def test_fuse_rejects_weights_that_cannot_be_normalised(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="weight"):
        fuse([series("a", [1.0])], weights, z_max=8.0)


def test_fuse_rejects_no_signals() -> None:
    with pytest.raises(ValueError, match="at least one"):
        fuse([], {}, z_max=8.0)


# --- kernel and window scores ---------------------------------------------------------


def test_kernel_sums_to_one_and_is_positive() -> None:
    kernel = peak_kernel(30, 0.65)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.all(kernel > 0)


def test_kernel_peaks_at_the_requested_position() -> None:
    assert int(np.argmax(peak_kernel(30, 0.65))) == 19  # sample centre (19 + 0.5) / 30 = 0.65
    assert int(np.argmax(peak_kernel(10, 0.25))) == 2


@pytest.mark.parametrize(("length", "position"), [(0, 0.5), (10, 0.0), (10, 1.0)])
def test_kernel_rejects_bad_parameters(length: int, position: float) -> None:
    with pytest.raises(ValueError, match="must"):
        peak_kernel(length, position)


def test_window_scores_best_window_puts_the_spike_at_the_kernel_peak() -> None:
    fused = np.zeros(100)
    fused[60] = 10.0
    kernel = peak_kernel(30, 0.65)
    scores = window_scores(fused, kernel)
    assert scores.shape == (71,)  # one score per start position that fits
    best_start = int(np.argmax(scores))
    assert best_start + 19 == 60  # spike sits 19 samples in: build-up before, reaction after


def test_window_scores_when_the_vod_is_shorter_than_a_window() -> None:
    assert window_scores(np.ones(5), peak_kernel(30, 0.5)).shape == (0,)


def test_candidate_windows_convert_indices_to_seconds_and_drop_zero_scores() -> None:
    windows = candidate_windows(np.array([0.0, 2.0, 0.0, 1.0]), hop_s=0.5, window_s=30.0)
    assert windows == [Window(0.5, 30.5, 2.0), Window(1.5, 31.5, 1.0)]


# --- IoU ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0.0, 10.0), (0.0, 10.0), 1.0),
        ((0.0, 10.0), (10.0, 20.0), 0.0),  # touching, half-open: no overlap
        ((0.0, 10.0), (20.0, 30.0), 0.0),
        ((0.0, 10.0), (5.0, 15.0), 5.0 / 15.0),
        ((0.0, 30.0), (10.0, 20.0), 10.0 / 30.0),  # one inside the other
    ],
)
def test_temporal_iou(a: tuple[float, float], b: tuple[float, float], expected: float) -> None:
    first, second = Window(*a, 0.0), Window(*b, 0.0)
    assert temporal_iou(first, second) == pytest.approx(expected)
    assert temporal_iou(second, first) == pytest.approx(expected)


# --- NMS (behaviour the temporary implementation already satisfies) ---------------------


def test_nms_of_nothing() -> None:
    assert nms([], iou_threshold=0.3) == []


def test_nms_keeps_non_overlapping_windows_best_first() -> None:
    low, high, mid = Window(0, 30, 1.0), Window(100, 130, 3.0), Window(200, 230, 2.0)
    assert nms([low, high, mid], iou_threshold=0.3) == [high, mid, low]


def test_nms_collapses_heavily_overlapping_windows_to_the_best() -> None:
    windows = [Window(float(s), float(s) + 30, 10.0 - abs(s - 50)) for s in range(40, 61)]
    assert nms(windows, iou_threshold=0.3) == [Window(50.0, 80.0, 10.0)]


def test_nms_max_keep_limits_the_output() -> None:
    windows = [Window(i * 100.0, i * 100.0 + 30, float(i)) for i in range(10)]
    kept = nms(windows, iou_threshold=0.3, max_keep=3)
    assert [w.score for w in kept] == [9.0, 8.0, 7.0]


def test_nms_suppresses_overlap_above_the_threshold() -> None:
    """IoU = 10 / 50 = 0.2, above a 0.1 threshold: the weaker window is a duplicate."""
    a, b = Window(0, 30, 2.0), Window(20, 50, 1.0)
    assert nms([a, b], iou_threshold=0.1) == [a]


def test_nms_does_not_modify_its_input() -> None:
    windows = [Window(0, 30, 1.0), Window(100, 130, 3.0)]
    nms(windows, iou_threshold=0.3)
    assert windows == [Window(0, 30, 1.0), Window(100, 130, 3.0)]


# --- end to end -----------------------------------------------------------------------


def test_rank_windows_finds_two_separate_moments_and_ranks_the_stronger_first() -> None:
    cfg = ScoringConfig(window_s=30.0, weights={"audio_rms": 1.0, "chat_rate": 1.0})
    audio = np.zeros(600)
    chat = np.zeros(600)
    audio[200] = 6.0  # one signal only
    audio[450] = 6.0  # both signals agree
    chat[450] = 6.0
    ranked = rank_windows(
        [SignalSeries("audio_rms", 1.0, audio), SignalSeries("chat_rate", 1.0, chat)], cfg, top_k=5
    )
    assert len(ranked) == 2
    assert ranked[0].start_s <= 450 < ranked[0].end_s
    assert ranked[1].start_s <= 200 < ranked[1].end_s
    assert ranked[0].score == pytest.approx(2 * ranked[1].score)
    assert all(w.duration_s == 30.0 for w in ranked)


def test_rank_windows_with_nothing_happening_returns_nothing() -> None:
    cfg = ScoringConfig(weights={"audio_rms": 1.0})
    assert rank_windows([SignalSeries("audio_rms", 1.0, np.zeros(300))], cfg, top_k=5) == []
