"""The run record of a benchmark, and its section in BENCHMARKS.md."""

from __future__ import annotations

import platform
import re
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from vodcut.bench.measure import Result
from vodcut.config import RenderConfig, ScoringConfig
from vodcut.doctor import Runner, check_gpu, run_command
from vodcut.eval.report import config_hash


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
    return platform.processor() or platform.machine()


def _package(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def environment(run: Runner = run_command) -> dict[str, str]:
    """What the numbers depend on. No machine or user name: the report is public."""
    smi = run(["nvidia-smi"])
    cuda = re.search(r"CUDA[^:|]*Version:\s*([0-9.]+)", smi.stdout) if smi else None
    ffmpeg = run(["ffmpeg", "-version"])
    found = re.match(r"ffmpeg version (\S+)", ffmpeg.stdout) if ffmpeg else None
    return {
        "GPU": check_gpu(run).detail,
        "CUDA (driver)": cuda.group(1) if cuda else "none",
        "CPU": _cpu_name(),
        "OS": f"{platform.system()} {platform.version()}",
        "ffmpeg": found.group(1) if found else "unknown",
        "faster-whisper": _package("faster-whisper"),
        "ctranslate2": _package("ctranslate2"),
        "Python": platform.python_version(),
    }


def bench_record(
    results: Sequence[Result],
    env: dict[str, str],
    sample: dict[str, Any],
    scoring: ScoringConfig,
    render: RenderConfig,
    git_sha: str,
    git_dirty: bool,
    timestamp: str,
    label: str,
) -> dict[str, Any]:
    return {
        "label": label,
        "timestamp": timestamp,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_hash": config_hash(scoring),
        "config": {"scoring": scoring.model_dump(mode="json"), "render": render.model_dump(mode="json")},
        "environment": env,
        "sample": sample,
        "results": [
            {
                "stage": r.stage,
                "variant": r.variant,
                "media_s": r.media_s,
                "cold_s": r.cold_s,
                "warm_s": r.warm_s,
                "median_s": r.median_s,
                "error": r.error,
                "note": r.note,
            }
            for r in results
        ],
    }


def render_bench(record: dict[str, Any]) -> str:
    sample = record["sample"]
    sha = record["git_sha"] + (" + uncommitted changes" if record["git_dirty"] else "")
    lines = [
        f"### {record['label']} ({record['timestamp']})",
        "",
        f"Commit `{sha}`, config `{record['config_hash']}`. Sample: {sample['length_s'] / 60:.1f} min of "
        f"{sample['height']}p video from {sample['start_s']:.0f} s into VOD {sample['vod']}, "
        f"with {sample['chat_messages']} chat messages.",
        "",
        *(f"- {name}: {value}" for name, value in record["environment"].items()),
        "",
        "| Stage | How | Video | First run | Median of warm runs | Warm range | Times real time | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in record["results"]:
        start = f"| {r['stage']} | {r['variant']} | {r['media_s']:.0f} s "
        if r["error"] is not None:
            reason = " ".join(r["error"].split()).replace("|", "/")[:120]
            lines.append(f"{start}| | could not run: {reason} | | | |")
            continue
        lines.append(
            f"{start}| {r['cold_s']:.2f} s | {r['median_s']:.2f} s "
            f"| {min(r['warm_s']):.2f} to {max(r['warm_s']):.2f} s "
            f"| {r['media_s'] / r['median_s']:.0f}x | {r['note']} |"
        )
    return "\n".join(lines) + "\n"
