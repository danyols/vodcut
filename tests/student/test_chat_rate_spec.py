"""STUDENT TASK 1 (Dan): the chat-rate scorer. Specification.

The file to edit is src/vodcut/scorers/chat_rate.py. Read the TODO there first.

These tests describe what the real scorer must do and the temporary one does not. They
are marked as expected failures so the suite stays green until you start.

HOW TO WORK ON THIS
  1. Delete the `pytestmark = ...` line below. The tests now fail for real.
  2. Run:  uv run pytest tests/student/test_chat_rate_spec.py -x
  3. Make them pass one at a time. Also keep tests/unit/test_scorers.py passing.

If you implement the scorer but forget step 1, the suite fails with "XPASS(strict)".
That is deliberate: it means "these pass now, remove the marker".
"""

from __future__ import annotations

import numpy as np
import pytest

from vodcut.config import ScoringConfig
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.chat_rate import chat_rate_series

pytestmark = [
    pytest.mark.student,
    pytest.mark.xfail(strict=True, reason="student task: chat_rate uses a TEMPORARY implementation"),
]

# Short windows so the tests are easy to reason about by hand.
CFG = ScoringConfig(baseline_window_s=60.0, min_baseline_s=10.0, chat_lag_s=0.0)


def chat_at_rate(start_s: int, end_s: int, per_second: int) -> list[ChatMessage]:
    """`per_second` messages in every one-second bin of [start_s, end_s)."""
    return [
        ChatMessage(t + (i + 0.5) / (per_second + 1), f"u{t}_{i}", "msg")
        for t in range(start_s, end_s)
        for i in range(per_second)
    ]


def test_a_lasting_busier_chat_becomes_the_new_normal() -> None:
    """Chat grows over a stream. Being busy for ten minutes is not a ten-minute highlight.

    The score must compare each second with the recent past (a rolling baseline), not
    with the whole VOD.
    """
    chat = chat_at_rate(0, 300, per_second=1) + chat_at_rate(300, 600, per_second=10)
    z = chat_rate_series(chat, duration_s=600.0, cfg=CFG).values
    assert z[300] > 5.0  # the jump itself is a surprise
    assert np.all(np.abs(z[400:]) < 0.5)  # 100 s later, 10 msg/s is simply normal


def test_scores_do_not_depend_on_the_future() -> None:
    """What happens at minute 50 cannot change how surprising minute 5 was.

    This matters for more than tidiness: a scorer that only looks backwards could run on
    a live stream.
    """
    early = chat_at_rate(0, 200, per_second=2) + [ChatMessage(100.5, f"b{i}", "!") for i in range(20)]
    quiet_future = early + chat_at_rate(200, 400, per_second=2)
    wild_future = early + chat_at_rate(200, 400, per_second=50)
    a = chat_rate_series(quiet_future, duration_s=400.0, cfg=CFG).values
    b = chat_rate_series(wild_future, duration_s=400.0, cfg=CFG).values
    np.testing.assert_allclose(a[:200], b[:200])


def test_perfectly_steady_chat_does_not_make_small_blips_look_huge() -> None:
    """Message counts are small integers, so the recent spread (MAD) is often exactly 0.

    Dividing by 0, or by a tiny number, turns "3 messages instead of 1" into an enormous
    score. Put a floor of 1 message under the scale.
    """
    chat = [*chat_at_rate(0, 120, per_second=1), ChatMessage(90.2, "x", "a"), ChatMessage(90.4, "y", "b")]
    z = chat_rate_series(chat, duration_s=120.0, cfg=CFG).values
    assert z[90] == pytest.approx(2.0)  # (3 - 1) / max(1.4826 * 0, 1)


def test_no_scores_before_there_is_enough_history() -> None:
    """The first seconds of a VOD have no baseline yet; scoring them is guessing."""
    chat = chat_at_rate(0, 60, per_second=1)
    chat += [ChatMessage(9.5, f"b{i}", "first!") for i in range(40)]  # burst in the last warm-up bin
    chat += [ChatMessage(10.5, f"c{i}", "hi") for i in range(3)]  # 4 messages in the first scored bin
    z = chat_rate_series(chat, duration_s=60.0, cfg=CFG).values
    assert np.all(z[:10] == 0.0)  # min_baseline_s = 10: bins 0-9 have under 10 bins of history
    # Bin 10 is the first with enough history. Its baseline is bins 0-9: nine 1s and one
    # 41, so median 1 and MAD 0 (the burst barely moves a median), and z = (4 - 1) / 1.
    assert z[10] == pytest.approx(3.0)


def test_a_spike_is_scored_against_noisy_history_using_the_mad() -> None:
    """With a noisy baseline the scale is 1.4826 * MAD, the robust stand-in for sigma."""
    counts = [2, 6, 10, 14, 18] * 12  # 60 s of history: median 10, MAD 4
    chat = [m for t, c in enumerate(counts) for m in chat_at_rate(t, t + 1, per_second=c)]
    chat += chat_at_rate(60, 61, per_second=40)
    z = chat_rate_series(chat, duration_s=61.0, cfg=CFG).values
    assert z[60] == pytest.approx((40 - 10) / (1.4826 * 4))
