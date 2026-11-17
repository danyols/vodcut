"""Rolling robust z-score: the spike detector every scorer shares."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from vodcut.scorers.normalize import rolling_robust_z

FloatArray = npt.NDArray[np.float64]


def reference(values: FloatArray, window: int, min_scale: float, min_periods: int) -> FloatArray:
    """Slow, obviously-correct version to check the vectorised one against."""
    out = np.zeros(len(values))
    for i in range(len(values)):
        past = values[max(0, i - window) : i]
        if len(past) < min_periods:
            continue
        median = np.median(past)
        mad = np.median(np.abs(past - median))
        out[i] = (values[i] - median) / max(1.4826 * mad, min_scale)
    return out


def test_empty_input() -> None:
    assert rolling_robust_z(np.array([]), window=10, min_scale=1.0).shape == (0,)


def test_constant_signal_scores_zero() -> None:
    z = rolling_robust_z(np.full(50, 7.0), window=10, min_scale=1.0)
    assert np.all(z == 0.0)


def test_first_sample_has_no_baseline_and_scores_zero() -> None:
    z = rolling_robust_z(np.array([100.0, 0.0, 0.0]), window=10, min_scale=1.0)
    assert z[0] == 0.0


def test_spike_on_flat_baseline_is_measured_in_units_of_min_scale() -> None:
    values = np.zeros(40)
    values[30] = 12.0
    z = rolling_robust_z(values, window=10, min_scale=2.0)
    assert z[30] == pytest.approx(6.0)  # MAD of a flat baseline is 0, so the floor applies


def test_baseline_excludes_the_current_sample() -> None:
    """If the spike were part of its own baseline it would partly cancel itself."""
    values = np.array([1.0, 1.0, 1.0, 9.0])
    z = rolling_robust_z(values, window=3, min_scale=1.0)
    assert z[3] == pytest.approx(8.0)


def test_one_spike_does_not_distort_the_scores_after_it() -> None:
    """The reason for median/MAD instead of mean/std."""
    values = np.zeros(60)
    values[30] = 1000.0
    z = rolling_robust_z(values, window=20, min_scale=1.0)
    assert np.all(z[31:] == 0.0)


def test_baseline_adapts_to_a_lasting_level_change() -> None:
    values = np.concatenate([np.zeros(50), np.full(50, 10.0)])
    z = rolling_robust_z(values, window=20, min_scale=1.0)
    assert z[50] == pytest.approx(10.0)  # the step itself is a surprise
    assert np.all(z[75:] == 0.0)  # once most of the window is at the new level, it is normal


def test_scale_uses_mad_when_the_baseline_is_noisy() -> None:
    past = np.array([0.0, 2.0, 4.0, 6.0, 8.0])  # median 4, MAD 2
    z = rolling_robust_z(np.append(past, 4.0 + 3 * 1.4826 * 2.0), window=5, min_scale=0.1)
    assert z[5] == pytest.approx(3.0)


def test_min_periods_holds_scores_at_zero_during_warm_up() -> None:
    values = np.arange(20, dtype=float)
    z = rolling_robust_z(values, window=10, min_scale=1.0, min_periods=5)
    assert np.all(z[:5] == 0.0)
    assert z[5] != 0.0


@pytest.mark.parametrize(("window", "min_periods"), [(1, 1), (7, 1), (7, 4), (50, 10), (500, 3)])
def test_matches_slow_reference_on_random_data(window: int, min_periods: int) -> None:
    rng = np.random.default_rng(1234)
    values = rng.normal(size=300).cumsum() + rng.normal(size=300) * 5
    got = rolling_robust_z(values, window=window, min_scale=0.5, min_periods=min_periods)
    np.testing.assert_allclose(got, reference(values, window, 0.5, min_periods), atol=1e-12)


def test_block_boundaries_do_not_change_the_result() -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(size=1000)
    whole = rolling_robust_z(values, window=30, min_scale=0.5)
    blocked = rolling_robust_z(values, window=30, min_scale=0.5, block_rows=64)
    np.testing.assert_array_equal(whole, blocked)


@pytest.mark.parametrize(
    ("window", "min_scale", "min_periods"),
    [(0, 1.0, 1), (5, 0.0, 1), (5, 1.0, 0), (5, 1.0, 6)],
)
def test_invalid_parameters_are_rejected(window: int, min_scale: float, min_periods: int) -> None:
    with pytest.raises(ValueError, match="must"):
        rolling_robust_z(np.zeros(10), window=window, min_scale=min_scale, min_periods=min_periods)


def test_non_finite_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        rolling_robust_z(np.array([1.0, np.nan]), window=2, min_scale=1.0)


def test_input_is_not_modified() -> None:
    values = np.arange(10, dtype=float)
    before = values.copy()
    rolling_robust_z(values, window=3, min_scale=1.0)
    np.testing.assert_array_equal(values, before)
