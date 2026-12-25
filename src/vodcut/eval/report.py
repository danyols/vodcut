"""Turning eval results into a run record (JSON) and the tables in EVAL.md.

The rule this module exists to enforce: no number is ever typed into EVAL.md. A run
writes a JSON record with its provenance (git commit, config hash, timestamp, which
components were still temporary), and the Markdown is rendered from that record.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vodcut.config import ScoringConfig
from vodcut.eval.harness import MIN_USABLE_CLIPS, VodEval, temporary_components

if TYPE_CHECKING:
    from vodcut.eval.run import InputRecord
    from vodcut.eval.sweep import VodSweep

REPORTS = (":(top,exclude)EVAL.md", ":(top,exclude)BENCHMARKS.md")  # written by the runs themselves
BEGIN_MARKER = "<!-- BEGIN GENERATED RESULTS: do not edit by hand -->"
END_MARKER = "<!-- END GENERATED RESULTS -->"
NO_RUNS = "No runs yet."  # placeholder inside the generated block until the first run


def config_hash(cfg: ScoringConfig) -> str:
    """Short fingerprint of every scoring setting, so two runs can be told apart."""
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def git_state(repo: Path) -> tuple[str, bool]:
    """(short commit hash, whether there are uncommitted changes). ("unknown", True) off git.

    The reports are ignored: every run appends to one, so counting it would mark each run after
    the first as dirty although the code is exactly the commit. Untracked files count only
    under src/: code the commit lacks. ``:(top)`` makes the checks cover the whole
    repository even when ``repo`` is a directory inside it.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL
        ).stdout.strip()

    try:
        changes = git("status", "--porcelain", "--untracked-files=no", "--", ":(top)", *REPORTS)
        new_code = git("ls-files", "--others", "--exclude-standard", "--", ":(top)src")
        return git("rev-parse", "--short", "HEAD"), bool(changes or new_code)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def run_record(
    vods: Sequence[VodEval],
    cfg: ScoringConfig,
    git_sha: str,
    git_dirty: bool,
    timestamp: str,
    label: str,
    split: str = "unspecified",
    inputs: Sequence[InputRecord] = (),
) -> dict[str, Any]:
    return {
        "label": label,
        "split": split,
        "timestamp": timestamp,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_hash": config_hash(cfg),
        "config": cfg.model_dump(mode="json"),
        "temporary_components": temporary_components(),
        "inputs": [dataclasses.asdict(entry) for entry in inputs],
        "vods": [dataclasses.asdict(vod) for vod in vods],
    }


def sweep_record(
    vods: Sequence[VodSweep],
    cfg: ScoringConfig,
    git_sha: str,
    git_dirty: bool,
    timestamp: str,
    label: str,
    inputs: Sequence[InputRecord],
) -> dict[str, Any]:
    """Like run_record, for a lag sweep. Always dev: a sweep is tuning."""
    record = run_record([], cfg, git_sha, git_dirty, timestamp, label, split="dev", inputs=inputs)
    return {**record, "vods": [dataclasses.asdict(vod) for vod in vods]}


def write_run(record: dict[str, Any], directory: Path, kind: str = "eval") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = str(record["timestamp"]).replace(":", "").replace("-", "")
    path = directory / f"{kind}-{stamp}-{record['git_sha']}.json"
    with path.open("x", encoding="utf-8", newline="\n") as handle:  # "x": never overwrite a run
        handle.write(json.dumps(record, indent=2) + "\n")
    return path


def _render_provenance(record: dict[str, Any]) -> list[str]:
    sha = record["git_sha"] + (" + uncommitted changes" if record["git_dirty"] else "")
    lines = [
        f"### {record['label']} ({record['timestamp']})",
        "",
        f"Commit `{sha}`, config `{record['config_hash']}`, {record['split']} VODs.",
    ]
    for entry in record["inputs"]:
        line = (
            f"- VOD {entry['video_id']}: ground truth `{entry['snapshot']}` "
            f"(sha256 `{entry['snapshot_sha256']}`), {entry['video_height']}p video"
        )
        if entry["signals_missing"]:
            line += f"; signals that could not run: {', '.join(entry['signals_missing'])}"
        lines.append(line)
    if record["inputs"]:
        lines.append("")
    temporary = record["temporary_components"]
    if temporary:
        lines.append(
            f"**Produced with temporary implementations of: {', '.join(temporary)}.** "
            "Re-run and record before/after when they are replaced."
        )
    return lines


def render_run(record: dict[str, Any]) -> str:
    """Markdown for one run: provenance, then one table per VOD."""
    lines = _render_provenance(record)
    for vod in record["vods"]:
        dropped = ", ".join(f"{count} {reason}" for reason, count in vod["dropped"].items() if count)
        lines += [
            "",
            f"**VOD {vod['video_id']}**: {vod['duration_s'] / 3600:.2f} h, "
            f"{vod['usable_clips']} usable clips in {vod['moments']} moments, "
            f"k = {vod['k']}, {vod['window_s']:g} s windows. Moments cover {vod['covered_frac']:.0%} of the "
            f"VOD; the longest is {vod['longest_moment_s']:.0f} s."
            + (f" Dropped: {dropped}." if dropped else ""),
        ]
        if not vod["eligible"]:
            lines.append(
                f"NOT ELIGIBLE: fewer than {MIN_USABLE_CLIPS} usable clips. Shown for debugging only; "
                "do not quote these numbers."
            )
        lines += ["", "| Method | precision@k | recall | clips returned | note |", "|---|---|---|---|---|"]
        for method in vod["methods"]:
            lines.append(
                f"| {method['method']} | {method['precision']:.2f} | {method['recall']:.2f} "
                f"| {method['predictions']} | |"
            )
        rnd = vod["random"]
        lines.append(
            f"| random | {rnd['precision_mean']:.2f} [{rnd['precision_lo']:.2f}, {rnd['precision_hi']:.2f}] "
            f"| {rnd['recall_mean']:.2f} [{rnd['recall_lo']:.2f}, {rnd['recall_hi']:.2f}] "
            f"| {vod['k']} | mean and 95% range over {rnd['trials']} trials, seed {rnd['seed']} |"
        )
    return "\n".join(lines) + "\n"


def render_sweep(record: dict[str, Any]) -> str:
    """Markdown for a lag sweep: per method, one row per lag and one column per VOD."""
    vods = record["vods"]
    lines = [*_render_provenance(record), "", "Each cell is precision@k / recall."]
    for vod in vods:
        note = "" if vod["eligible"] else f" NOT ELIGIBLE: fewer than {MIN_USABLE_CLIPS} usable clips."
        lines.append(
            f"- VOD {vod['video_id']}: {vod['duration_s'] / 3600:.2f} h, {vod['usable_clips']} usable clips "
            f"in {vod['moments']} moments, k = {vod['k']}.{note}"
        )

    def row(name: str, cells: Sequence[tuple[float, float]]) -> str:
        mean = (sum(p for p, _ in cells) / len(cells), sum(r for _, r in cells) / len(cells))
        return f"| {name} | " + " | ".join(f"{p:.2f} / {r:.2f}" for p, r in [*cells, mean]) + " |"

    chance = row("random", [(v["random"]["precision_mean"], v["random"]["recall_mean"]) for v in vods])
    results = {
        (r["method"], r["lag_s"], v["video_id"]): (r["precision"], r["recall"])
        for v in vods
        for r in v["rows"]
    }
    for method in dict.fromkeys(method for method, _, _ in results):
        lines += [
            "",
            f"**{method}**",
            "",
            "| chat lag | " + " | ".join(f"VOD {v['video_id']}" for v in vods) + " | mean |",
            "|---" * (len(vods) + 2) + "|",
        ]
        for lag_s in sorted({lag for _, lag, _ in results}):
            cells = [results[method, lag_s, v["video_id"]] for v in vods]
            lines.append(row(f"{lag_s:g} s", cells))
        lines.append(chance)
    return "\n".join(lines) + "\n"


def check_eval_md(path: Path) -> str:
    """EVAL.md's text, or an error if results could not be added to it.

    Called before a run starts too, so that hours of scoring are not lost to a bad path.
    """
    if not path.is_file():
        raise ValueError(f"{path} not found; run from the repository root, or pass its path")
    text = path.read_text(encoding="utf-8")
    begin, end = text.find(BEGIN_MARKER), text.find(END_MARKER)
    if begin < 0 or end < begin:
        raise ValueError(f"{path} is missing the generated-results marker comments, or they are reversed")
    return text


def append_to_eval_md(path: Path, section: str) -> None:
    """Add a rendered run to EVAL.md, after earlier runs, inside the generated block."""
    before, block = check_eval_md(path).split(BEGIN_MARKER, 1)
    earlier, tail = block.split(END_MARKER, 1)
    earlier = earlier.replace(NO_RUNS, "").strip()
    parts = [f"{before}{BEGIN_MARKER}", earlier, section.strip(), f"{END_MARKER}{tail}"]
    updated = "\n\n".join(part for part in parts if part)
    path.write_text(updated, encoding="utf-8", newline="\n")
