"""Evaluation logic: ground-truth filtering, moment merging, matching, metrics, baselines."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vodcut.core import Window
from vodcut.eval.baselines import random_baseline, random_windows
from vodcut.eval.ground_truth import Clip, Moment, merge_moments, usable_clips
from vodcut.eval.matching import match_predictions, matches, overlap_s
from vodcut.eval.metrics import precision_at_k, recall


def helix_clip(**overrides: object) -> dict[str, object]:
    clip: dict[str, object] = {
        "id": "c1",
        "video_id": "111",
        "vod_offset": 100,
        "duration": 30.0,
        "view_count": 5,
        "created_at": "2026-11-01T00:00:00Z",
    }
    clip.update(overrides)
    return clip


# --- ground truth ---------------------------------------------------------------------


def test_usable_clips_keeps_clips_of_the_target_vod_with_an_offset() -> None:
    clips, dropped = usable_clips([helix_clip()], video_id="111")
    # vod_offset is where the clip ENDS, whatever the Twitch docs say (DECISIONS.md D20).
    assert clips == [Clip("c1", 70.0, 30.0, 5)]
    assert clips[0].end_s == 100.0
    assert dropped == {"other_video": 0, "no_video": 0, "no_offset": 0, "bad_duration": 0, "duplicate": 0}


def test_a_clip_longer_than_its_offset_starts_at_zero() -> None:
    clips, _ = usable_clips([helix_clip(vod_offset=12)], video_id="111")
    assert (clips[0].start_s, clips[0].end_s) == (0.0, 12.0)


def test_usable_clips_counts_every_reason_for_dropping() -> None:
    raw = [
        helix_clip(id="ok"),
        helix_clip(id="other", video_id="999"),
        helix_clip(id="gone", video_id=""),  # VOD deleted
        helix_clip(id="pending", vod_offset=None),  # offset not set yet
        helix_clip(id="zero", duration=0),
        helix_clip(id="ok"),  # Helix pagination can repeat items
        helix_clip(id="negative", vod_offset=-3),
        helix_clip(id="nothing", vod_offset=0),  # would end before it began
    ]
    clips, dropped = usable_clips(raw, video_id="111")
    assert [c.id for c in clips] == ["ok"]
    assert dropped == {"other_video": 1, "no_video": 1, "no_offset": 3, "bad_duration": 1, "duplicate": 1}


def test_merge_moments_merges_overlapping_clips_of_one_moment() -> None:
    clips = [Clip("a", 100, 30, 10), Clip("b", 110, 30, 5), Clip("c", 500, 20, 1)]
    assert merge_moments(clips) == [
        Moment(100.0, 140.0, clip_count=2, views=15),
        Moment(500.0, 520.0, clip_count=1, views=1),
    ]


def test_merge_moments_is_independent_of_input_order() -> None:
    clips = [Clip("c", 500, 20, 1), Clip("b", 110, 30, 5), Clip("a", 100, 30, 10)]
    assert len(merge_moments(clips)) == 2


def test_merge_moments_does_not_merge_clips_that_only_touch() -> None:
    assert len(merge_moments([Clip("a", 0, 30, 1), Clip("b", 30, 30, 1)])) == 2


def test_merge_moments_handles_a_clip_inside_another() -> None:
    assert merge_moments([Clip("a", 0, 60, 1), Clip("b", 10, 5, 1), Clip("c", 55, 10, 1)]) == [
        Moment(0.0, 65.0, clip_count=3, views=3)
    ]


def test_merge_moments_of_nothing() -> None:
    assert merge_moments([]) == []


# --- matching -------------------------------------------------------------------------


def test_overlap_seconds() -> None:
    assert overlap_s(0, 30, 20, 50) == 10
    assert overlap_s(0, 30, 30, 60) == 0  # touching
    assert overlap_s(0, 30, 100, 130) == 0
    assert overlap_s(0, 100, 20, 30) == 10


@pytest.mark.parametrize(
    ("window", "moment", "expected"),
    [
        ((100, 130), (110, 122), True),  # short clip fully inside the prediction
        ((100, 130), (124, 136), True),  # 6 s of a 12 s clip: exactly half counts
        ((100, 130), (125, 137), False),  # 5 s of 12 s
        ((100, 130), (0, 400), True),  # prediction inside a long merged moment
        ((100, 130), (116, 400), False),  # 14 s of the 30 s prediction
        ((100, 130), (115, 400), True),  # 15 s of 30 s
        ((100, 130), (130, 160), False),
    ],
)
def test_matching_rule_is_half_of_the_shorter_interval(
    window: tuple[float, float], moment: tuple[float, float], expected: bool
) -> None:
    assert matches(Window(*window, 1.0), Moment(*moment, clip_count=1, views=0), 0.5) is expected


def test_match_predictions_reports_hits_in_rank_order_and_moments_found() -> None:
    moments = [Moment(100, 130, 1, 0), Moment(500, 520, 1, 0), Moment(900, 930, 1, 0)]
    predictions = [Window(495, 525, 3.0), Window(0, 30, 2.0), Window(105, 135, 1.0)]
    result = match_predictions(predictions, moments, 0.5)
    assert result.hits == [True, False, True]
    assert result.moments_hit == {0, 1}


def test_two_predictions_on_one_moment_are_both_correct_but_it_counts_once_for_recall() -> None:
    moments = [Moment(0, 200, 5, 0), Moment(900, 930, 1, 0)]
    predictions = [Window(10, 40, 2.0), Window(120, 150, 1.0)]
    result = match_predictions(predictions, moments, 0.5)
    assert result.hits == [True, True]
    assert result.moments_hit == {0}


def test_match_predictions_with_nothing() -> None:
    assert match_predictions([], [Moment(0, 10, 1, 0)], 0.5).hits == []
    assert match_predictions([Window(0, 30, 1.0)], [], 0.5).hits == [False]


# --- metrics (more precision_at_k cases: tests/student/test_precision_at_k_spec.py) -----


def test_precision_at_k_ordinary_case() -> None:
    assert precision_at_k([True, False, True, True], k=4) == 0.75


def test_precision_at_k_only_looks_at_the_top_k() -> None:
    assert precision_at_k([True, False, True, True], k=2) == 0.5


def test_precision_at_k_ignores_hits_after_position_k() -> None:
    assert precision_at_k([False, False, True, True, True], k=2) == 0.0
    assert precision_at_k([True], k=1) == 1.0


def test_recall() -> None:
    assert recall(moments_hit=3, total_moments=12) == 0.25
    assert recall(moments_hit=0, total_moments=12) == 0.0


def test_recall_with_no_ground_truth_is_an_error() -> None:
    with pytest.raises(ValueError, match="no ground-truth"):
        recall(moments_hit=0, total_moments=0)


# --- random baseline ------------------------------------------------------------------


def test_random_windows_are_inside_the_vod_sorted_and_do_not_overlap() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        windows = random_windows(duration_s=600.0, window_s=30.0, k=10, rng=rng)
        assert len(windows) == 10
        assert all(w.duration_s == pytest.approx(30.0) for w in windows)
        assert windows[0].start_s >= 0
        assert windows[-1].end_s <= 600.0 + 1e-9
        assert all(a.end_s <= b.start_s + 1e-9 for a, b in itertools.pairwise(windows))


def test_random_windows_fill_the_vod_exactly_when_there_is_no_slack() -> None:
    windows = random_windows(duration_s=90.0, window_s=30.0, k=3, rng=np.random.default_rng(0))
    assert [w.start_s for w in windows] == pytest.approx([0.0, 30.0, 60.0])


def test_random_windows_that_cannot_fit_are_an_error() -> None:
    with pytest.raises(ValueError, match="fit"):
        random_windows(duration_s=60.0, window_s=30.0, k=3, rng=np.random.default_rng(0))


def test_random_windows_cover_the_vod_uniformly() -> None:
    rng = np.random.default_rng(1)
    starts = [random_windows(1000.0, 10.0, 1, rng)[0].start_s for _ in range(4000)]
    assert np.mean(starts) == pytest.approx(495.0, abs=15.0)  # uniform on [0, 990]
    assert min(starts) < 20
    assert max(starts) > 970


def test_random_baseline_is_reproducible_for_a_seed() -> None:
    moments = [Moment(100, 130, 1, 0), Moment(400, 430, 1, 0)]
    first = random_baseline(moments, 3600.0, 30.0, k=5, trials=200, seed=42)
    again = random_baseline(moments, 3600.0, 30.0, k=5, trials=200, seed=42)
    assert first == again


def test_random_baseline_matches_the_closed_form_for_one_window() -> None:
    """One 30 s moment, one random 30 s window in an hour.

    A hit needs >= 15 s overlap, i.e. a start within 15 s either side of the moment's
    start: a 30 s range out of the 3570 s of possible starts.
    """
    stats = random_baseline([Moment(1000, 1030, 1, 0)], 3600.0, 30.0, k=1, trials=40000, seed=0)
    assert stats.precision_mean == pytest.approx(30 / 3570, rel=0.15)
    assert stats.recall_mean == pytest.approx(30 / 3570, rel=0.15)
    # A hit is rarer than 1 in 40, so both ends of the 95% range are 0: the mean of a
    # skewed distribution can sit outside its own percentile range.
    assert stats.precision_lo == stats.precision_hi == 0.0
    assert stats.trials == 40000


def test_random_baseline_with_everything_clipped_always_hits() -> None:
    stats = random_baseline([Moment(0, 3600, 50, 0)], 3600.0, 30.0, k=5, trials=50, seed=0)
    assert stats.precision_mean == 1.0
    assert stats.recall_mean == 1.0
