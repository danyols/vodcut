"""Scorer behaviour on small hand-built inputs.

These are the properties the pipeline relies on. The stricter specification for the
chat-rate scorer (a student task) lives in tests/student/test_chat_rate_spec.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from vodcut.config import ScoringConfig
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.audio_rms import audio_rms_series, rms_dbfs
from vodcut.scorers.chat_rate import chat_rate_series
from vodcut.scorers.keyword_burst import keyword_burst_series, keyword_user_counts, tokens

CFG = ScoringConfig(baseline_window_s=20.0, min_baseline_s=5.0, chat_lag_s=0.0)


def steady_chat(duration_s: int, per_second: int = 1, text: str = "hello") -> list[ChatMessage]:
    return [
        ChatMessage(t + i / (per_second + 1), f"user{t}_{i}", text)
        for t in range(duration_s)
        for i in range(per_second)
    ]


# --- audio ----------------------------------------------------------------------------


def test_rms_dbfs_full_scale_square_wave_is_zero_db() -> None:
    samples = np.array([32767, -32767] * 100, dtype=np.int16)
    assert rms_dbfs(samples) == pytest.approx(0.0, abs=0.01)


def test_rms_dbfs_half_amplitude_is_minus_six_db() -> None:
    samples = np.array([16384, -16384] * 100, dtype=np.int16)
    assert rms_dbfs(samples) == pytest.approx(-6.02, abs=0.01)


def test_rms_dbfs_silence_and_empty_hit_the_floor_not_minus_infinity() -> None:
    assert rms_dbfs(np.zeros(100, dtype=np.int16)) == -100.0
    assert rms_dbfs(np.array([], dtype=np.int16)) == -100.0


def test_rms_dbfs_does_not_overflow_int16() -> None:
    """Squaring int16 in int16 arithmetic wraps around; the result must still be right."""
    samples = np.full(1000, -32768, dtype=np.int16)
    assert rms_dbfs(samples) == pytest.approx(0.0, abs=0.01)


def test_audio_series_spikes_where_the_audio_gets_loud() -> None:
    db = np.full(60, -30.0)
    db[40] = -6.0
    series = audio_rms_series(db, CFG)
    assert series.name == "audio_rms"
    assert series.hop_s == CFG.hop_s
    assert int(np.argmax(series.values)) == 40
    assert series.values[40] == pytest.approx(24.0)  # 24 dB above a flat baseline, 1 dB floor


def test_audio_series_is_zero_during_warm_up() -> None:
    db = np.full(60, -30.0)
    db[2] = 0.0
    assert np.all(audio_rms_series(db, CFG).values[:5] == 0.0)


# --- chat rate (behaviour the temporary implementation already satisfies) ---------------


def test_chat_rate_series_shape_and_name() -> None:
    series = chat_rate_series(steady_chat(30), duration_s=30.0, cfg=CFG)
    assert series.name == "chat_rate"
    assert series.hop_s == CFG.hop_s
    assert series.values.shape == (30,)


def test_chat_rate_peaks_at_a_burst() -> None:
    chat = steady_chat(60) + [ChatMessage(40.5, f"burst{i}", "OMG") for i in range(30)]
    series = chat_rate_series(chat, duration_s=60.0, cfg=CFG)
    assert int(np.argmax(series.values)) == 40
    assert series.values[40] > 5.0


def test_chat_rate_is_backdated_by_the_lag() -> None:
    chat = steady_chat(60) + [ChatMessage(40.5, f"burst{i}", "OMG") for i in range(30)]
    cfg = CFG.model_copy(update={"chat_lag_s": 10.0})
    series = chat_rate_series(chat, duration_s=60.0, cfg=cfg)
    assert int(np.argmax(series.values)) == 30


def test_chat_rate_with_no_messages_is_all_zero() -> None:
    series = chat_rate_series([], duration_s=10.0, cfg=CFG)
    np.testing.assert_array_equal(series.values, np.zeros(10))


# --- keywords -------------------------------------------------------------------------


def test_tokens_are_casefolded_and_stripped_of_edge_punctuation() -> None:
    assert tokens("LUL!!! that's   KEKW, ok?") == ["lul", "that's", "kekw", "ok"]


def test_keyword_counts_count_unique_users_not_messages() -> None:
    chat = [
        ChatMessage(1.1, "spammer", "LUL"),
        ChatMessage(1.2, "spammer", "LUL LUL LUL"),
        ChatMessage(1.3, "spammer", "LUL"),
        ChatMessage(1.4, "other", "lul"),
        ChatMessage(2.5, "third", "nothing relevant"),
    ]
    counts = keyword_user_counts(chat, ["LUL"], duration_s=4.0, hop_s=1.0)
    np.testing.assert_array_equal(counts, [0.0, 2.0, 0.0, 0.0])


def test_keyword_match_is_whole_token() -> None:
    chat = [ChatMessage(0.5, "a", "LULW"), ChatMessage(0.6, "b", "notLUL")]
    np.testing.assert_array_equal(keyword_user_counts(chat, ["LUL"], 1.0, 1.0), [0.0])


def test_keyword_series_ignores_a_burst_of_irrelevant_chat() -> None:
    chat = steady_chat(60) + [ChatMessage(40.5, f"burst{i}", "anyone know the song") for i in range(30)]
    series = keyword_burst_series(chat, duration_s=60.0, cfg=CFG)
    assert series.name == "keyword_burst"
    assert np.all(series.values == 0.0)


def test_keyword_series_peaks_at_an_emote_burst_and_is_backdated() -> None:
    chat = steady_chat(60) + [ChatMessage(40.5, f"burst{i}", "KEKW") for i in range(30)]
    cfg = CFG.model_copy(update={"chat_lag_s": 10.0})
    series = keyword_burst_series(chat, duration_s=60.0, cfg=cfg)
    assert int(np.argmax(series.values)) == 30
    assert series.values[30] == pytest.approx(30.0)  # 30 users over a zero baseline, floor of 1
