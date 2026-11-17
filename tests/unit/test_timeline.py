"""Timestamp math: mapping event times onto the shared 1 Hz timeline."""

from __future__ import annotations

import numpy as np
import pytest

from vodcut.scorers.timeline import bin_counts, n_bins, shift_earlier


@pytest.mark.parametrize(
    ("duration_s", "hop_s", "expected"),
    [(0.0, 1.0, 0), (30.0, 1.0, 30), (30.2, 1.0, 31), (0.3, 1.0, 1), (10.0, 0.5, 20), (3.0, 0.1, 30)],
)
def test_n_bins_covers_the_whole_duration(duration_s: float, hop_s: float, expected: int) -> None:
    assert n_bins(duration_s, hop_s) == expected  # 3.0/0.1 is 29.999... in floating point


def test_n_bins_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="hop_s"):
        n_bins(10.0, 0.0)
    with pytest.raises(ValueError, match="duration_s"):
        n_bins(-1.0, 1.0)


def test_bin_counts_uses_half_open_bins() -> None:
    counts = bin_counts([0.0, 0.999, 1.0, 2.5, 2.5], duration_s=4.0, hop_s=1.0)
    np.testing.assert_array_equal(counts, [2.0, 1.0, 2.0, 0.0])


def test_bin_counts_drops_events_outside_the_vod() -> None:
    counts = bin_counts([-0.5, 3.0, 99.0], duration_s=3.0, hop_s=1.0)
    np.testing.assert_array_equal(counts, [0.0, 0.0, 0.0])


def test_bin_counts_keeps_an_event_in_a_partial_last_bin() -> None:
    counts = bin_counts([2.1], duration_s=2.2, hop_s=1.0)
    np.testing.assert_array_equal(counts, [0.0, 0.0, 1.0])


def test_bin_counts_with_no_events() -> None:
    np.testing.assert_array_equal(bin_counts([], duration_s=2.0, hop_s=1.0), [0.0, 0.0])


def test_bin_counts_respects_hop() -> None:
    counts = bin_counts([0.4, 0.6, 1.9], duration_s=2.0, hop_s=0.5)
    np.testing.assert_array_equal(counts, [1.0, 1.0, 0.0, 1.0])


def test_shift_earlier_moves_values_toward_the_start() -> None:
    """Chat reacts ~lag seconds late, so a reaction at t is evidence about t - lag."""
    shifted = shift_earlier(np.array([0.0, 0.0, 0.0, 5.0, 0.0]), lag_s=2.0, hop_s=1.0)
    np.testing.assert_array_equal(shifted, [0.0, 5.0, 0.0, 0.0, 0.0])


def test_shift_earlier_fills_the_tail() -> None:
    shifted = shift_earlier(np.array([1.0, 2.0, 3.0]), lag_s=1.0, hop_s=1.0, fill=-1.0)
    np.testing.assert_array_equal(shifted, [2.0, 3.0, -1.0])


def test_shift_by_zero_returns_an_equal_copy() -> None:
    values = np.array([1.0, 2.0])
    shifted = shift_earlier(values, lag_s=0.0, hop_s=1.0)
    np.testing.assert_array_equal(shifted, values)
    assert shifted is not values


def test_shift_longer_than_the_series_leaves_only_fill() -> None:
    np.testing.assert_array_equal(shift_earlier(np.array([1.0, 2.0]), lag_s=10.0, hop_s=1.0), [0.0, 0.0])


def test_shift_rounds_lag_to_the_nearest_bin() -> None:
    values = np.array([0.0, 0.0, 0.0, 0.0, 9.0])
    np.testing.assert_array_equal(shift_earlier(values, lag_s=1.4, hop_s=1.0), [0.0, 0.0, 0.0, 9.0, 0.0])
    np.testing.assert_array_equal(shift_earlier(values, lag_s=1.6, hop_s=1.0), [0.0, 0.0, 9.0, 0.0, 0.0])
    np.testing.assert_array_equal(shift_earlier(values, lag_s=1.0, hop_s=0.5), [0.0, 0.0, 9.0, 0.0, 0.0])


def test_negative_lag_is_rejected() -> None:
    with pytest.raises(ValueError, match="lag_s"):
        shift_earlier(np.zeros(3), lag_s=-1.0, hop_s=1.0)
