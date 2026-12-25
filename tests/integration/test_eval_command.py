"""`vodcut eval` end to end on the synthetic fixture, through real ffmpeg.

The ground truth is made up: these numbers test the command, they are not results.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from vodcut import cli
from vodcut.eval.helix import Video
from vodcut.eval.report import BEGIN_MARKER, END_MARKER, NO_RUNS
from vodcut.eval.snapshot import Snapshot, write_snapshot

pytestmark = pytest.mark.integration

FIXTURE_CONFIG = Path(__file__).parent.parent / "fixtures" / "fixture.toml"


@pytest.fixture
def workdir(tmp_path: Path, fixture_video: Path, fixture_chat: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty project holding the fixture as VOD 111, with one clip on the planted highlight."""
    monkeypatch.chdir(tmp_path)
    vod = tmp_path / "data" / "vods" / "111"
    vod.mkdir(parents=True)
    shutil.copy(fixture_video, vod / "video.mp4")
    shutil.copy(fixture_chat, vod / "chat.json")
    snapshot(duration_s=30)
    (tmp_path / "EVAL.md").write_text(f"{BEGIN_MARKER}\n\n{NO_RUNS}\n\n{END_MARKER}\n", encoding="utf-8")
    return tmp_path


def snapshot(duration_s: int, hour: int = 1) -> None:
    now = datetime(2026, 11, 3, hour, tzinfo=UTC)
    clips: list[dict[str, Any]] = [{"id": "a", "video_id": "111", "vod_offset": 22, "duration": 5.0}]
    write_snapshot(
        Snapshot(fetched_at=now, video=Video("111", "7", now, duration_s), clips=clips), Path("data/helix")
    )


def run_eval(*extra: str) -> Result:
    args = ["eval", "111", "--config", str(FIXTURE_CONFIG), "--label", "fixture", "--split", "dev", *extra]
    return CliRunner().invoke(cli.app, args)


def test_eval_records_the_run_and_appends_the_same_numbers_to_eval_md(workdir: Path) -> None:
    result = run_eval()
    assert result.exit_code == 0, result.output
    (path,) = (workdir / "data" / "eval").glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    vod = record["vods"][0]
    fusion = vod["methods"][0]
    assert (vod["k"], fusion["method"], fusion["precision"], fusion["recall"]) == (1, "fusion", 1.0, 1.0)
    assert vod["eligible"] is False  # one clip: never quotable
    assert record["split"] == "dev"
    entry = record["inputs"][0]
    assert entry["signals_missing"] == []
    assert entry["video_height"] > 0
    assert len(entry["chat_sha256"]) == 12
    assert vod["covered_frac"] == pytest.approx(5 / 30, abs=0.01)
    report = (workdir / "EVAL.md").read_text(encoding="utf-8")
    assert "| fusion | 1.00 | 1.00 | 1 |" in report
    assert "NOT ELIGIBLE" in report
    assert NO_RUNS not in report


def test_eval_without_chat_says_which_signals_are_missing(workdir: Path) -> None:
    assert run_eval("--no-chat").exit_code == 0
    report = (workdir / "EVAL.md").read_text(encoding="utf-8")
    assert "signals that could not run: chat_rate, keyword_burst" in report


def test_a_length_mismatch_stops_the_run_and_leaves_no_trace(workdir: Path) -> None:
    before = (workdir / "EVAL.md").read_text(encoding="utf-8")
    snapshot(duration_s=3600, hour=2)
    result = run_eval()
    assert result.exit_code == 1
    assert "incomplete" in result.output
    assert not (workdir / "data" / "eval").exists()
    assert (workdir / "EVAL.md").read_text(encoding="utf-8") == before


def test_sweep_lag_records_and_appends_one_row_per_lag(workdir: Path) -> None:
    args = ["sweep-lag", "111", "--config", str(FIXTURE_CONFIG), "--lags", "0,3"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    (path,) = (workdir / "data" / "eval").glob("sweep-*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["split"] == "dev"
    assert {row["lag_s"] for row in record["vods"][0]["rows"]} == {0.0, 3.0}
    assert "| 3 s | 1.00 / 1.00 |" in (workdir / "EVAL.md").read_text(encoding="utf-8")


def test_a_swept_vod_can_no_longer_be_held_out(workdir: Path) -> None:
    CliRunner().invoke(cli.app, ["sweep-lag", "111", "--config", str(FIXTURE_CONFIG), "--lags", "3"])
    result = run_eval("--split", "test")  # the last --split wins
    assert result.exit_code == 1
    assert "already used as 'dev'" in result.output
