"""The scorers the pipeline runs, as thin adapters over each module's pure function."""

from __future__ import annotations

from dataclasses import dataclass

from vodcut.core import SignalSeries
from vodcut.scorers import audio_rms, chat_rate, keyword_burst, scene_change
from vodcut.scorers.base import Input, Scorer, VodContext


@dataclass(frozen=True)
class AudioRmsScorer:
    name: str = audio_rms.NAME
    needs: frozenset[Input] = frozenset({"audio"})

    def score(self, ctx: VodContext) -> SignalSeries:
        return audio_rms.audio_rms_series(ctx.require_audio(), ctx.cfg)


@dataclass(frozen=True)
class ChatRateScorer:
    name: str = chat_rate.NAME
    needs: frozenset[Input] = frozenset({"chat"})

    def score(self, ctx: VodContext) -> SignalSeries:
        return chat_rate.chat_rate_series(ctx.require_chat(), ctx.duration_s, ctx.cfg)


@dataclass(frozen=True)
class KeywordBurstScorer:
    name: str = keyword_burst.NAME
    needs: frozenset[Input] = frozenset({"chat"})

    def score(self, ctx: VodContext) -> SignalSeries:
        return keyword_burst.keyword_burst_series(ctx.require_chat(), ctx.duration_s, ctx.cfg)


@dataclass(frozen=True)
class SceneChangeScorer:
    name: str = scene_change.NAME
    needs: frozenset[Input] = frozenset({"scene"})

    def score(self, ctx: VodContext) -> SignalSeries:
        return scene_change.scene_change_series(ctx.require_scene(), ctx.duration_s, ctx.cfg)


DEFAULT_SCORERS: tuple[Scorer, ...] = (
    AudioRmsScorer(),
    ChatRateScorer(),
    KeywordBurstScorer(),
    SceneChangeScorer(),
)
