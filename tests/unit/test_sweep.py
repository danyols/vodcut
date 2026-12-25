"""The chat-lag sweep: same VOD and ground truth, only the lag changes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vodcut.config import ScoringConfig
from vodcut.eval.ground_truth import Clip
from vodcut.eval.report import render_sweep, sweep_record
from vodcut.eval.run import check_split
from vodcut.eval.sweep import VodSweep, parse_lags, sweep_vod
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.base import VodContext
from vodcut.scorers.registry import DEFAULT_SCORERS

HOUR = 3600.0
MOMENTS = [600, 1200, 1800, 2400, 3000]
TRUE_LAG = 60
CFG = ScoringConfig(weights={"chat_rate": 1.0, "keyword_burst": 1.0})


def sweep(lags: list[float]) -> VodSweep:
    """Chat that reacts exactly TRUE_LAG seconds after each clipped moment."""
    chat = [ChatMessage(m + TRUE_LAG, f"u{i}", "LUL") for m in MOMENTS for i in range(30)]
    clips = [Clip(str(m), m - 5.0, 10.0) for m in MOMENTS]
    ctx = VodContext(duration_s=HOUR, cfg=CFG, chat=chat)
    active = [s for s in DEFAULT_SCORERS if "chat" in s.needs]
    return sweep_vod("111", ctx, active, clips, lags)


def test_the_true_lag_wins_and_a_wrong_one_finds_nothing() -> None:
    result = sweep([0.0, 60.0])
    assert result.k == 5
    keyword = {row.lag_s: row for row in result.rows if row.method == "keyword_burst only"}
    assert keyword[60.0].precision == 1.0
    assert keyword[0.0].precision == 0.0


def test_only_methods_that_depend_on_chat_are_swept() -> None:
    methods = [row.method for row in sweep([10.0]).rows]
    assert methods == ["fusion", "chat_rate only", "keyword_burst only"]


@pytest.mark.parametrize("text", ["", "a", "5,-1", "5,5", "nan"])
def test_bad_lags_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="lags"):
        parse_lags(text)


def test_lags_are_sorted() -> None:
    assert parse_lags("10, 0,2.5") == [0.0, 2.5, 10.0]


def test_report_shows_every_vod_beside_the_mean_and_the_random_row() -> None:
    record = sweep_record(
        [sweep([0.0, 60.0])], CFG, git_sha="abc", git_dirty=False, timestamp="t", label="lag", inputs=[]
    )
    assert record["split"] == "dev"
    text = render_sweep(record)
    assert "| chat lag | VOD 111 | mean |" in text
    assert "| 60 s | 1.00 / 1.00 | 1.00 / 1.00 |" in text
    assert "| random |" in text
    assert "keyword_burst only" in text


def test_a_vod_cannot_change_sides(tmp_path: Path) -> None:
    """Tuning on a VOD already reported as held out would invalidate that result."""
    old = {"split": "test", "vods": [{"video_id": "111"}]}
    (tmp_path / "eval-1.json").write_text(json.dumps(old), encoding="utf-8")
    check_split(tmp_path, ["111"], "test")
    check_split(tmp_path, ["222"], "dev")
    with pytest.raises(ValueError, match="111"):
        check_split(tmp_path, ["222", "111"], "dev")
    check_split(tmp_path / "missing", ["111"], "dev")
