"""Keyword/emote burst scorer: many different viewers posting reaction emotes at once.

Chat rate alone cannot tell a highlight from a poll, a raid, or everyone answering a
question. Reaction emotes (LUL, KEKW, Pog, "clip it") are a more specific signal.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vodcut.config import ScoringConfig
from vodcut.core import FloatArray, SignalSeries
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.normalize import rolling_robust_z
from vodcut.scorers.timeline import n_bins, shift_earlier

NAME = "keyword_burst"
MIN_SCALE_USERS = 1.0  # counts are small integers, so MAD is often 0; one user is the floor
_EDGE_PUNCTUATION = ".,!?:;\"'()[]"


def tokens(text: str) -> list[str]:
    """Whitespace-separated words, case-folded, with punctuation stripped from the ends."""
    stripped = (word.strip(_EDGE_PUNCTUATION).casefold() for word in text.split())
    return [word for word in stripped if word]


def keyword_user_counts(
    messages: Sequence[ChatMessage], keywords: Sequence[str], duration_s: float, hop_s: float
) -> FloatArray:
    """Per bin: how many *distinct users* posted a message containing a keyword.

    Distinct users, not messages, so one person spamming an emote counts once. Matching is
    on whole tokens, so "LUL" does not match "LULW" or a word that happens to contain it.
    """
    bins = n_bins(duration_s, hop_s)
    lexicon = {keyword.casefold() for keyword in keywords}
    users_per_bin: list[set[str]] = [set() for _ in range(bins)]
    for message in messages:
        if not 0 <= message.t_s < duration_s:
            continue
        index = int(message.t_s / hop_s + 1e-9)
        if index < bins and not lexicon.isdisjoint(tokens(message.text)):
            users_per_bin[index].add(message.user)
    return np.array([len(users) for users in users_per_bin], dtype=np.float64)


def keyword_burst_series(
    messages: Sequence[ChatMessage], duration_s: float, cfg: ScoringConfig
) -> SignalSeries:
    counts = keyword_user_counts(messages, cfg.keywords, duration_s, cfg.hop_s)
    z = rolling_robust_z(
        counts,
        window=cfg.baseline_bins,
        min_scale=MIN_SCALE_USERS,
        min_periods=cfg.min_baseline_bins,
    )
    return SignalSeries(NAME, cfg.hop_s, shift_earlier(z, cfg.chat_lag_s, cfg.hop_s))
