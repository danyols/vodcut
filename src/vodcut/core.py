"""The two data types the whole pipeline passes around."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class SignalSeries:
    """One signal sampled on the shared timeline: ``values[i]`` covers ``[i*hop_s, (i+1)*hop_s)``.

    Every scorer returns one of these with the same ``hop_s`` and length, which is what
    lets fusion be plain array arithmetic and makes any scorer swappable for another.
    """

    name: str
    hop_s: float
    values: FloatArray

    def __post_init__(self) -> None:
        if self.hop_s <= 0:
            raise ValueError(f"hop_s must be positive, got {self.hop_s}")
        if self.values.ndim != 1:
            raise ValueError(f"values must be 1-D, got shape {self.values.shape}")
        if not np.all(np.isfinite(self.values)):
            raise ValueError(f"signal {self.name!r} contains non-finite values")

    @property
    def duration_s(self) -> float:
        return len(self.values) * self.hop_s


@dataclass(frozen=True)
class Window:
    """A candidate clip: the half-open interval ``[start_s, end_s)`` and how good it looks."""

    start_s: float
    end_s: float
    score: float

    def __post_init__(self) -> None:
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError(f"Window needs 0 <= start_s < end_s, got [{self.start_s}, {self.end_s})")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s
