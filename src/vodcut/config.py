"""Typed configuration. Every tunable number in scoring and fusion lives here."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_KEYWORDS: tuple[str, ...] = (
    # Reaction emotes and phrases. Matching is whole-token and case-insensitive.
    "LUL", "LULW", "KEKW", "OMEGALUL", "PogChamp", "Pog", "POGGERS", "PogU",
    "LMAO", "LOL", "OMG", "WTF", "clip", "clipped", "monkaS", "Sadge", "Pepega",
)  # fmt: skip

DEFAULT_WEIGHTS: dict[str, float] = {
    "audio_rms": 1.0,
    "chat_rate": 1.0,
    "keyword_burst": 1.0,
    "scene_change": 0.5,
}


class ScoringConfig(BaseModel):
    # allow_inf_nan=False: `window_s = inf` is valid TOML and passes "greater than 0".
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    hop_s: float = Field(1.0, gt=0, description="Timeline resolution shared by every signal.")
    baseline_window_s: float = Field(
        300.0, gt=0, description="How much recent past defines 'normal' for the rolling baseline."
    )
    min_baseline_s: float = Field(
        30.0, gt=0, description="Scores are held at zero until this much history exists."
    )
    z_max: float = Field(8.0, gt=0, description="Per-signal z-scores are clipped to [0, z_max] in fusion.")
    chat_lag_s: float = Field(
        25.0, ge=0, description="Chat reacts late; chat signals are shifted this much earlier."
    )
    window_s: float = Field(30.0, gt=0, description="Length of every candidate clip.")
    peak_position: float = Field(
        0.65, gt=0, lt=1, description="Where in the clip the strongest moment should sit (0=start, 1=end)."
    )
    nms_iou: float = Field(0.1, ge=0, le=1, description="Clips overlapping more than this are duplicates.")
    clips_per_hour: float = Field(
        5.0, gt=0, description="Clips returned per hour of VOD (also k in the eval)."
    )
    scene_fps: float = Field(2.0, gt=0, description="Frames per second sampled for scene detection.")
    scene_threshold: float = Field(
        0.3, gt=0, le=1, description="ffmpeg scene score at or above this counts as a cut."
    )
    scene_rate_window_s: float = Field(10.0, gt=0, description="Cuts are counted over this centred window.")
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    keywords: tuple[str, ...] = DEFAULT_KEYWORDS

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_baseline_s > self.baseline_window_s:
            raise ValueError("min_baseline_s cannot exceed baseline_window_s")
        negative = [name for name, weight in self.weights.items() if weight < 0]
        if negative:
            raise ValueError(f"weights must be non-negative: {negative}")
        return self

    def _bins(self, seconds: float) -> int:
        return max(1, round(seconds / self.hop_s))

    @property
    def baseline_bins(self) -> int:
        return self._bins(self.baseline_window_s)

    @property
    def min_baseline_bins(self) -> int:
        return min(self._bins(self.min_baseline_s), self.baseline_bins)

    @property
    def window_bins(self) -> int:
        return self._bins(self.window_s)


def load_scoring_config(path: Path | None) -> ScoringConfig:
    """Read the ``[scoring]`` table of a TOML file. No file, or no table, means defaults."""
    if path is None:
        return ScoringConfig()
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    table = data.get("scoring", {})
    if not isinstance(table, dict):
        raise ValueError(f"'scoring' in {path} must be a table ([scoring]), not {type(table).__name__}")
    return ScoringConfig(**table)
