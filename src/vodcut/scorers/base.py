"""The scorer plug-in contract.

A scorer declares which raw inputs it needs and turns them into a SignalSeries. It does no
I/O: the pipeline loads the inputs once (timed as decode stages) and hands every scorer
the same VodContext. That keeps scorers trivially testable and means two scorers that
need the same input (both chat scorers) do not load it twice.

To add a signal: write a class with ``name``, ``needs`` and ``score``, add it to
scorers/registry.py, and give it a weight in the config.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from vodcut.config import ScoringConfig
from vodcut.core import FloatArray, SignalSeries
from vodcut.ingest.chat import ChatMessage

Input = Literal["audio", "scene", "chat"]


@dataclass(frozen=True)
class VodContext:
    """Everything a scorer may read. An input that was not loaded is None."""

    duration_s: float
    cfg: ScoringConfig
    audio_db: FloatArray | None = None  # loudness per timeline bin, dBFS
    scene_frames: Sequence[tuple[float, float]] | None = None  # (time_s, scene score)
    chat: Sequence[ChatMessage] | None = None

    def require_audio(self) -> FloatArray:
        if self.audio_db is None:
            raise ValueError("audio was not loaded for this VOD")
        return self.audio_db

    def require_scene(self) -> Sequence[tuple[float, float]]:
        if self.scene_frames is None:
            raise ValueError("scene scores were not loaded for this VOD")
        return self.scene_frames

    def require_chat(self) -> Sequence[ChatMessage]:
        if self.chat is None:
            raise ValueError("chat was not loaded for this VOD")
        return self.chat


class Scorer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def needs(self) -> frozenset[Input]: ...

    def score(self, ctx: VodContext) -> SignalSeries: ...
