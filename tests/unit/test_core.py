from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from vodcut.core import SignalSeries, Window


def test_signal_series_duration() -> None:
    assert SignalSeries("x", 0.5, np.zeros(10)).duration_s == 5.0


@pytest.mark.parametrize(
    ("hop_s", "values", "match"),
    [
        (0.0, np.zeros(3), "hop_s"),
        (1.0, np.zeros((2, 2)), "1-D"),
        (1.0, np.array([0.0, np.inf]), "finite"),
    ],
)
def test_signal_series_validates(hop_s: float, values: npt.NDArray[np.float64], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SignalSeries("x", hop_s, values)


def test_window_duration() -> None:
    assert Window(10.0, 40.0, 1.5).duration_s == 30.0


@pytest.mark.parametrize(("start_s", "end_s"), [(5.0, 5.0), (5.0, 4.0), (-1.0, 4.0)])
def test_window_validates(start_s: float, end_s: float) -> None:
    with pytest.raises(ValueError, match="Window"):
        Window(start_s, end_s, 0.0)
