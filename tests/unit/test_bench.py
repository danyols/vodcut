from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from vodcut.bench.cases import scene_on_gpu_command, shift_chat
from vodcut.bench.measure import Case, Result, measure, measure_all
from vodcut.bench.report import bench_record, environment, render_bench
from vodcut.config import RenderConfig, ScoringConfig
from vodcut.doctor import CommandResult
from vodcut.ingest.chat import ChatMessage


def test_the_first_run_is_kept_apart_from_the_median() -> None:
    durations = iter([9.0, 3.0, 1.0, 2.0])
    now = [0.0]

    def work() -> str:
        now[0] += next(durations)
        return "7 words"

    result = measure(Case("s", "v", 60.0, work), warm=3, clock=lambda: now[0])
    assert result.note == "7 words"
    assert (result.cold_s, result.warm_s, result.median_s) == (9.0, [3.0, 1.0, 2.0], 2.0)


def test_a_variant_that_fails_is_recorded_and_the_others_still_run() -> None:
    def broken() -> None:
        raise RuntimeError("no NVENC")

    seen: list[str] = []
    cases = [Case("encode", "NVENC", 30, broken), Case("encode", "libx264", 30, lambda: None)]
    first, second = measure_all(cases, lambda case: seen.append(case.variant))
    assert (first.error, first.median_s) == ("RuntimeError: no NVENC", None)
    assert second.error is None
    assert seen == ["NVENC", "libx264"]


def test_chat_is_cut_and_shifted_with_the_sample() -> None:
    chat = [ChatMessage(t, "u", str(t)) for t in (9.0, 10.0, 15.0, 20.0)]
    assert [(m.t_s, m.text) for m in shift_chat(chat, 10.0, 10.0)] == [(0.0, "10.0"), (5.0, "15.0")]


def test_the_gpu_variant_only_changes_the_decoder() -> None:
    command = scene_on_gpu_command(Path("v.mp4"), ScoringConfig())
    at = command.index("-hwaccel")
    assert command[at : at + 4] == ["-hwaccel", "cuda", "-i", "v.mp4"]


SMI = "| NVIDIA-SMI 610.88    Driver Version: 610.88    CUDA Version: 13.1  |"


def fake_run(args: Sequence[str], timeout_s: float = 60.0) -> CommandResult | None:
    if args[0] == "ffmpeg":
        return CommandResult(0, "ffmpeg version 9.1-full Copyright", "")
    if len(args) == 1:
        return CommandResult(0, SMI, "")
    return CommandResult(0, "NVIDIA GeForce RTX 2080, 610.88, 8192", "")


def test_the_environment_names_what_the_numbers_depend_on() -> None:
    env = environment(fake_run)
    assert (env["CUDA (driver)"], env["ffmpeg"]) == ("13.1", "9.1-full")
    assert "RTX 2080" in env["GPU"]
    assert "610.88" in env["GPU"]


def test_the_environment_of_a_pc_without_a_gpu() -> None:
    def nothing(args: Sequence[str], timeout_s: float = 60.0) -> CommandResult | None:
        return None

    assert environment(nothing)["CUDA (driver)"] == "none"


def test_the_report_comes_from_the_saved_record() -> None:
    results = [
        Result("encode", "NVENC", 30.0, 5.0, [2.0, 3.0, 4.0], note="fine"),
        Result("encode", "libx264", 30.0, error="RuntimeError: a | b\nc"),
    ]
    sample = {"vod": "1", "start_s": 60.0, "length_s": 600.0, "height": 480, "chat_messages": 7}
    record = bench_record(
        results, {"GPU": "X"}, sample, ScoringConfig(), RenderConfig(), "abc", True, "2026", "first"
    )
    text = render_bench(json.loads(json.dumps(record)))
    assert "### first (2026)" in text
    assert "`abc + uncommitted changes`" in text
    assert "| encode | NVENC | 30 s | 5.00 s | 3.00 s | 2.00 to 4.00 s | 10x | fine |" in text
    assert "could not run: RuntimeError: a / b c" in text
    assert "- GPU: X" in text
