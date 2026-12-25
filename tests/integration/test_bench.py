from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.bench import cases as cases_module
from vodcut.bench import measure as measure_module

pytestmark = pytest.mark.integration


def test_bench_writes_a_record_and_the_report(
    fixture_video: Path, fixture_chat: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every case really runs here, except speech recognition, which needs a model download."""
    folder = tmp_path / "vods" / "123"
    folder.mkdir(parents=True)
    shutil.copy(fixture_video, folder / "video.mp4")
    shutil.copy(fixture_chat, folder / "chat.json")
    report = tmp_path / "BENCHMARKS.md"
    shutil.copy(Path(__file__).parents[2] / "BENCHMARKS.md", report)
    before = report.read_text(encoding="utf-8")
    monkeypatch.setattr(cases_module, "CLIP_S", 2.0)
    monkeypatch.setattr(measure_module.measure, "__defaults__", (1, time.perf_counter))
    monkeypatch.setattr(cases_module, "_speech", lambda *args: lambda: None)
    config = Path(__file__).parents[1] / "fixtures" / "fixture.toml"
    args: list[Any] = ["bench", folder / "video.mp4", "--label", "test", "--start", "0", "--minutes", "0.4"]
    args += ["--config", config, "--data-dir", tmp_path, "--bench-md", report]
    result = CliRunner().invoke(cli.app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    (saved,) = (tmp_path / "bench").glob("*.json")
    record = json.loads(saved.read_text())
    by_name = {(r["stage"], r["variant"]): r for r in record["results"]}
    assert len(by_name) == 9
    gpu_only = {("scene detection", "NVDEC"), ("encode 1080x1920", "NVENC")}
    assert [key for key, r in by_name.items() if r["error"] and key not in gpu_only] == []
    assert record["sample"]["length_s"] == pytest.approx(24, abs=2.5)
    after = report.read_text(encoding="utf-8")
    assert "### test (" in after
    assert after.startswith(before.split("No runs yet.")[0].rstrip())
    assert not list((tmp_path / "bench").glob("*.mp4"))
