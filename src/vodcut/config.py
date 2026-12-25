"""Typed configuration. Every tunable number in scoring and fusion lives here."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_KEYWORDS: tuple[str, ...] = (
    # Reaction emotes and phrases. Matching is whole-token and case-insensitive.
    "LUL", "LULW", "KEKW", "OMEGALUL", "PogChamp", "Pog", "POGGERS", "PogU",
    "LMAO", "LOL", "OMG", "WTF", "clip", "clipped", "monkaS", "Sadge", "Pepega",
)  # fmt: skip

DEFAULT_WEIGHTS: dict[str, float] = {
    "audio_rms": 1.0,
    "chat_rate": 1.0,
    "keyword_burst": 1.0,
    # Off, so the picture is not even decoded: that took most of the scoring time and did not
    # improve the clips (DECISIONS.md D33).
    "scene_change": 0.0,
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
        5.0, ge=0, description="Chat reacts late; chat signals are shifted this much earlier."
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


CaptionStyle = Literal["plain", "highlight", "big"]


class RenderConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    facecam: tuple[float, float, float, float] | None = Field(
        None,
        description="Facecam as fractions of the frame: left, top, width, height. "
        "Set: facecam above gameplay. Not set: the whole picture over a blurred background.",
    )
    encoder: Literal["auto", "h264_nvenc", "libx264"] = "auto"
    whisper_model: str = Field(
        "large-v3-turbo",
        description="faster-whisper model used for the captions. 'small' is faster on a CPU.",
    )
    language: str | None = Field(None, description="Spoken language, e.g. 'en'. Not set: detected per clip.")
    hotwords: str = Field(
        "lowkey, highkey, bro, chat, no cap, bruh, gonna, W, L",
        description="Words the captions should expect, such as slang, emotes and names. "
        "Without this, 'lowkey' came out as 'Loki'.",
    )
    max_dark_frac: float = Field(
        0.5, ge=0, le=1, description="A clip whose picture is dark for more than this share is skipped."
    )
    caption_style: CaptionStyle = Field(
        "plain",
        description="plain: white text. highlight: the word being said is yellow. "
        "big: one or two large words at a time, in capitals.",
    )
    max_words: int = Field(4, ge=1, description="Words per caption.")
    max_chars: int = Field(22, ge=1, description="Characters per caption.")
    max_gap_s: float = Field(0.8, ge=0, description="A longer pause than this ends a caption.")

    @field_validator("facecam")
    @classmethod
    def _inside_frame(
        cls, box: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if box is not None:
            x, y, w, h = box
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 + 1e-9 or y + h > 1 + 1e-9:
                raise ValueError(f"facecam must lie inside the frame (fractions from 0 to 1), got {box}")
            if min(w, h) < 0.02:
                raise ValueError(f"facecam is too small to show: {box}")
        return box


def _load_table(path: Path | None, name: str) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("rb") as handle:
        table = tomllib.load(handle).get(name, {})
    if not isinstance(table, dict):
        raise ValueError(f"'{name}' in {path} must be a table ([{name}]), not {type(table).__name__}")
    return table


def load_scoring_config(path: Path | None) -> ScoringConfig:
    """Read the ``[scoring]`` table of a TOML file. No file, or no table, means defaults."""
    return ScoringConfig(**_load_table(path, "scoring"))


def load_render_config(path: Path | None) -> RenderConfig:
    """Read the ``[render]`` table of a TOML file. No file, or no table, means defaults."""
    return RenderConfig(**_load_table(path, "render"))
