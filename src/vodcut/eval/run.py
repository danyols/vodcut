"""One eval run: gather each VOD's files, score it, compare with the ground truth.

Decoding a VOD takes minutes, so everything that can be wrong with the inputs is checked
for every VOD (``prepare_vod``) before the first one is decoded.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from vodcut.config import ScoringConfig
from vodcut.eval.ground_truth import Clip, usable_clips
from vodcut.eval.harness import VodEval, evaluate_vod
from vodcut.eval.snapshot import latest_snapshot_path, load_snapshot
from vodcut.eval.sweep import VodSweep, sweep_vod
from vodcut.ingest import media
from vodcut.ingest.chat import load_chat
from vodcut.ingest.download import vod_paths
from vodcut.pipeline import clips_for_duration, load_vod, score_vod

# How far the file's length may be from Twitch's figure for the VOD. Covers rounding and a
# trailing segment; anything larger means the two do not describe the same recording.
DURATION_TOLERANCE_S = 60.0


@dataclass(frozen=True)
class VodInputs:
    video_id: str
    video: Path
    chat: Path | None
    twitch_duration_s: float
    snapshot_name: str
    snapshot_sha256: str
    clips: list[Clip]
    dropped: dict[str, int]


@dataclass(frozen=True)
class InputRecord:
    """What a VOD's numbers were computed from. Stored in the run record."""

    video_id: str
    snapshot: str
    snapshot_sha256: str
    video_height: int | None
    video_bytes: int
    chat_sha256: str | None
    signals_missing: list[str]  # weighted signals that could not run on this VOD


def prepare_vod(data_dir: Path, video_id: str, use_chat: bool) -> VodInputs:
    paths = vod_paths(data_dir, video_id)
    if not paths.video.is_file():
        raise ValueError(f"{paths.video} not found; run: vodcut download {video_id}")
    if use_chat and not paths.chat.is_file():
        raise ValueError(
            f"{paths.chat} not found; run: vodcut download {video_id}, "
            "or pass --no-chat to evaluate without the chat signals"
        )
    snapshot_path = latest_snapshot_path(data_dir / "helix", video_id)
    snapshot = load_snapshot(snapshot_path)
    if snapshot.video.id != video_id:
        raise ValueError(f"{snapshot_path} describes VOD {snapshot.video.id}, not {video_id}")
    clips, dropped = usable_clips(snapshot.clips, video_id)
    if not clips:
        raise ValueError(f"VOD {video_id} has no usable clips in {snapshot_path} (dropped: {dropped})")
    return VodInputs(
        video_id=video_id,
        video=paths.video,
        chat=paths.chat if use_chat else None,
        twitch_duration_s=float(snapshot.video.duration_s),
        snapshot_name=snapshot_path.name,
        snapshot_sha256=_sha256(snapshot_path),
        clips=clips,
        dropped=dropped,
    )


def check_split(eval_dir: Path, video_ids: Sequence[str], split: str) -> None:
    """Refuse to use a VOD as dev after it was held out, or the other way round.

    Held-out numbers only mean something if nothing was ever tuned on those VODs.
    """
    for path in sorted(eval_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        used = {vod["video_id"] for vod in record["vods"]}
        clash = sorted(used.intersection(video_ids))
        if clash and record["split"] != split:
            raise ValueError(
                f"VOD {', '.join(clash)} was already used as {record['split']!r} in {path.name}; "
                f"it cannot be used as {split!r} now"
            )


def check_duration(video_id: str, file_s: float, twitch_s: float) -> None:
    """Refuse a file that does not cover the same stretch of time as the ground truth.

    k and the random baseline depend on the length, and clips beyond the end of the file
    could never be found, so the numbers would be wrong with nothing to show it.
    """
    if abs(file_s - twitch_s) <= DURATION_TOLERANCE_S:
        return
    cause = (
        "the download is incomplete"
        if file_s < twitch_s
        else f"the snapshot was taken before the stream ended; run: vodcut snapshot {video_id}"
    )
    raise ValueError(
        f"VOD {video_id}: the file is {file_s:.0f}s long but Twitch reported {twitch_s:.0f}s. "
        f"Probably {cause}"
    )


def evaluate_inputs(inputs: VodInputs, cfg: ScoringConfig) -> tuple[VodEval, InputRecord]:
    messages = load_chat(inputs.chat) if inputs.chat is not None else None
    scored = score_vod(inputs.video, messages, cfg)
    result = evaluate_vod(
        inputs.video_id, scored.signals, inputs.clips, scored.duration_s, cfg, inputs.dropped
    )
    return result, _input_record(inputs, cfg, {signal.name for signal in scored.signals})


def sweep_inputs(
    inputs: VodInputs, cfg: ScoringConfig, lags: Sequence[float]
) -> tuple[VodSweep, InputRecord]:
    messages = load_chat(inputs.chat) if inputs.chat is not None else None
    ctx, active = load_vod(inputs.video, messages, cfg)
    result = sweep_vod(inputs.video_id, ctx, active, inputs.clips, lags)
    return result, _input_record(inputs, cfg, {scorer.name for scorer in active})


def check_request(video_id: str, duration_s: float, cfg: ScoringConfig) -> None:
    """Refuse a k and clip length that the random baseline could not lay out."""
    k = clips_for_duration(duration_s, cfg.clips_per_hour)
    window_s = cfg.window_bins * cfg.hop_s
    if k * window_s > duration_s:
        raise ValueError(f"VOD {video_id}: {k} clips of {window_s:g}s do not fit in {duration_s:.0f}s")


def check_heights(heights: Mapping[str, int | None]) -> None:
    """Refuse VODs of different resolutions in one run: scene detection reads the picture."""
    if len(set(heights.values())) > 1:
        listed = ", ".join(f"{video_id}: {height}p" for video_id, height in heights.items())
        raise ValueError(f"the videos have different resolutions ({listed}); download them all at one")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _input_record(inputs: VodInputs, cfg: ScoringConfig, ran: set[str]) -> InputRecord:
    missing = sorted(name for name, weight in cfg.weights.items() if weight > 0 and name not in ran)
    return InputRecord(
        video_id=inputs.video_id,
        snapshot=inputs.snapshot_name,
        snapshot_sha256=inputs.snapshot_sha256,
        video_height=media.probe(inputs.video).height,
        video_bytes=inputs.video.stat().st_size,
        chat_sha256=_sha256(inputs.chat) if inputs.chat is not None else None,
        signals_missing=missing,
    )
