from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.bench import cases as cases_module
from vodcut.bench import measure as measure_module
from vodcut.bench.cases import make_cases
from vodcut.bench.measure import measure
from vodcut.config import RenderConfig, ScoringConfig
from vodcut.eval.report import BEGIN_MARKER, END_MARKER, NO_RUNS
from vodcut.pipeline import score_vod

GPU_NAMES = ("GPU", "NVDEC")

pytestmark = pytest.mark.integration


def test_bench_writes_a_record_and_the_report(
    fixture_video: Path, fixture_chat: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every case really runs here, except speech recognition, which needs a model download."""
    folder = tmp_path / "vods" / "123"
    folder.mkdir(parents=True)
    # The fixture is 30 s long; play it three times to have more than the shortest sample.
    loop = ["ffmpeg", "-v", "error", "-stream_loop", "2", "-i", str(fixture_video), "-c", "copy"]
    subprocess.run([*loop, str(folder / "video.mp4")], check=True)
    shutil.copy(fixture_chat, folder / "chat.json")
    report = tmp_path / "BENCHMARKS.md"
    report.write_text(f"# Before\n\n{BEGIN_MARKER}\n\n{NO_RUNS}\n\n{END_MARKER}\n", encoding="utf-8")
    monkeypatch.setattr(cases_module, "CLIP_S", 2.0)
    monkeypatch.setattr(measure_module.measure, "__defaults__", (1, time.perf_counter))
    monkeypatch.setattr(cases_module, "_speech", lambda *args: lambda: None)
    scored: list[tuple[Any, ScoringConfig]] = []
    real = score_vod

    def spy(video: Path, chat: Any, cfg: ScoringConfig) -> Any:
        scored.append((chat, cfg))
        return real(video, chat, cfg)

    monkeypatch.setattr(cases_module, "score_vod", spy)
    config = Path(__file__).parents[1] / "fixtures" / "fixture.toml"
    args: list[Any] = ["bench", folder / "video.mp4", "--label", "test", "--start", "0", "--minutes", "1"]
    args += ["--config", config, "--data-dir", tmp_path, "--bench-md", report]
    result = CliRunner().invoke(cli.app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    (saved,) = (tmp_path / "bench").glob("*.json")
    record = json.loads(saved.read_text())
    by_name = {(r["stage"], r["variant"]): r for r in record["results"]}
    assert len(by_name) == 9
    gpu_only = {("scene detection", "NVDEC"), ("encode 1080x1920", "NVENC")}
    assert [key for key, r in by_name.items() if r["error"] and key not in gpu_only] == []
    assert record["sample"]["length_s"] == pytest.approx(60, abs=2.5)
    after = report.read_text(encoding="utf-8")
    assert "### test (" in after
    assert after.startswith(f"# Before\n\n{BEGIN_MARKER}")
    assert NO_RUNS not in after
    assert record["sample"]["chat_messages"] > 0
    assert all(chat for chat, _ in scored)
    assert {cfg.weights["scene_change"] > 0 for _, cfg in scored} == {False, True}
    assert not list((tmp_path / "bench").glob("*.mp4"))


def test_a_gpu_case_that_really_used_the_cpu_is_an_error(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def transcribe(self, *args: Any, **options: Any) -> Any:
            raise RuntimeError("out of memory")

    class Works:
        def transcribe(self, *args: Any, **options: Any) -> Any:
            return [], None

    monkeypatch.setattr(cases_module, "CLIP_S", 2.0)
    monkeypatch.setattr(cases_module, "whisper_model", lambda name, d: Broken() if d == "cuda" else Works())
    script = [sys.executable, "-c", "import sys; print('falling back to software', file=sys.stderr)"]
    monkeypatch.setattr(cases_module, "scene_on_gpu_command", lambda *args: script)
    cases = make_cases(fixture_video, [], tmp_path, ScoringConfig(), RenderConfig())
    errors = {(c.stage, c.variant): measure(c, warm=0).error or "" for c in cases if c.variant in GPU_NAMES}
    assert "fell back to the cpu" in errors[f"captions ({RenderConfig().whisper_model})", "GPU"]
    assert "falling back to software" in errors["scene detection", "NVDEC"]
    speech_on_cpu = next(c for c in cases if c.variant == "CPU" and "captions" in c.stage)
    assert "no speech" in (measure(speech_on_cpu, warm=0).error or "")


def test_a_sample_shorter_than_a_clip_is_refused(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cases_module, "CLIP_S", 40.0)
    with pytest.raises(ValueError, match="shorter than one"):
        make_cases(fixture_video, [], tmp_path, ScoringConfig(), RenderConfig())
