"""Turn a stretch of a VOD into a finished vertical clip."""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vodcut.config import RenderConfig
from vodcut.core import Window
from vodcut.ingest import media
from vodcut.ingest.pieces import fetch_stretch
from vodcut.render.captions import Word, ass_document, group_words, words_at_once
from vodcut.render.layout import Box, render_command
from vodcut.timing import StageTiming, stage

logger = logging.getLogger("vodcut.render")

CAPTIONS_FILE = "captions.ass"
MAX_SHORTFALL_S = 0.5


def nvenc_problem() -> str | None:
    """Why NVENC cannot be used here, or None if a real test encode works."""
    from vodcut.doctor import Status, check_nvenc, run_command

    result = check_nvenc(run_command, "")
    return None if result.status is Status.OK else result.detail


def choose_encoder(wanted: str, problem: Callable[[], str | None] = nvenc_problem) -> str:
    if wanted != "auto":
        return wanted
    reason = problem()
    if reason is None:
        return "h264_nvenc"
    logger.warning("encoding with libx264 on the CPU: %s", reason)
    return "libx264"


def parse_time(text: str) -> float:
    """Seconds from ``"90"``, ``"1:30"`` or ``"1:00:00"``."""
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    total = 0.0
    for part in parts:
        total = total * 60 + float(part)
    if not math.isfinite(total) or total < 0:
        raise ValueError(text)
    return total


def parse_span(text: str) -> tuple[float, float]:
    """``"90-120"`` or ``"1:30-2:00"`` as (start_s, end_s)."""
    try:
        start, end = (parse_time(part) for part in text.split("-"))
    except ValueError as exc:
        raise ValueError(f"span must look like 90-120 or 1:30-2:00, got {text!r}") from exc
    if end <= start:
        raise ValueError(f"span must end after it starts, got {text!r}")
    return start, end


def clip_name(rank: int, start_s: float) -> str:
    seconds = int(start_s)
    return f"clip_{rank:02d}_{seconds // 3600}h{seconds // 60 % 60:02d}m{seconds % 60:02d}s.mp4"


def words_in_clip(words: Sequence[Word], length_s: float) -> list[Word]:
    """Trim word times to the clip and drop words outside it.

    A word of zero length is kept: whisper gives some real words the same start and end.
    """
    inside = [w for w in words if w.end_s >= 0 and w.start_s < length_s]
    return [Word(max(0.0, w.start_s), min(length_s, w.end_s), w.text) for w in inside]


def parse_box(text: str) -> tuple[float, ...]:
    """``"0,0.1,0.25,0.25"``. Whether the box makes sense is checked by RenderConfig."""
    try:
        numbers = tuple(float(part) for part in text.split(","))
    except ValueError:
        numbers = ()
    if len(numbers) != 4:
        raise ValueError(f"facecam needs four numbers (left,top,width,height), got {text!r}")
    return numbers


def data_dir_of(video: Path) -> Path | None:
    """The data folder of a file saved by ``vodcut download``, or None for any other file."""
    folder = video.resolve().parent
    is_vod = folder.name.isascii() and folder.name.isdigit() and folder.parent.name == "vods"
    return folder.parent.parent if is_vod else None


def add_names(hotwords: str, names: str) -> str:
    """Names the captions should expect, added to the configured words."""
    return ", ".join(part for part in (hotwords.strip(), names.strip()) if part)


def pick_visible(
    windows: Sequence[Window], dark_of: Callable[[Window], float], count: int, max_dark_frac: float
) -> tuple[list[Window], list[Window]]:
    """The best ``count`` windows that have a picture to show, and the dark ones passed over.

    ``dark_of`` decodes video, so it is only called until enough windows are found.
    """
    kept: list[Window] = []
    skipped: list[Window] = []
    for window in windows:
        if len(kept) >= count:
            break
        (skipped if dark_of(window) > max_dark_frac else kept).append(window)
    return kept, skipped


def vod_id_of(video: Path) -> str:
    """The VOD ID of a file saved by ``vodcut download``: the name of its folder."""
    name = video.resolve().parent.name
    if not (name.isascii() and name.isdigit()):
        raise ValueError(
            f"--hq needs a video saved by `vodcut download` (.../<vod id>/video.mp4), not {video}"
        )
    return name


def _encode(folder: Path, partial: Path, command: Callable[[str], list[str]], encoder: str) -> None:
    """Encode, going back to libx264 if NVENC passed its check but fails on the real clip."""
    try:
        media.run_in(folder, command(encoder))
    except media.MediaError as exc:
        if encoder == "libx264":
            raise
        logger.warning("%s failed, encoding with libx264: %s", encoder, exc)
        partial.unlink(missing_ok=True)
        media.run_in(folder, command("libx264"))


def render_clip(
    video: Path,
    start_s: float,
    end_s: float,
    target: Path,
    cfg: RenderConfig,
    encoder: str,
    transcribe: Callable[[npt.NDArray[np.float32]], list[Word]] | None,
    timings: list[StageTiming] | None = None,
    picture_url: str | None = None,
    job_id: str | None = None,
) -> None:
    """Render ``[start_s, end_s)`` to ``target``. ``transcribe=None`` means no captions.

    ``picture_url`` is the same VOD in full quality. The clip is then made from there, and
    ``video`` is not used. Speech recognition always hears the same file that is rendered, so
    the captions cannot be out of step with the clip.

    Work happens in a temporary folder beside the target, so the final name only ever
    holds a finished clip.
    """
    facecam = Box(*cfg.facecam) if cfg.facecam is not None else None
    source = video.resolve()
    length_s = end_s - start_s
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".render-") as name:
        folder = Path(name).resolve()
        if picture_url is not None:
            with stage("fetch_picture", sink=timings, job_id=job_id):
                source, start_s = fetch_stretch(picture_url, start_s, end_s, folder)
                end_s = start_s + length_s
        captions = []
        if transcribe is not None:
            with stage("asr", sink=timings, job_id=job_id):
                words = transcribe(media.decode_clip_audio(source, start_s, end_s))
            captions = group_words(
                words_in_clip(words, length_s),
                words_at_once(cfg.caption_style, cfg.max_words),
                cfg.max_chars,
                cfg.max_gap_s,
            )
            (folder / CAPTIONS_FILE).write_text(
                ass_document(captions, cfg.caption_style), encoding="utf-8", newline="\n"
            )
        burned = CAPTIONS_FILE if captions else None
        partial = folder / "clip.mp4"

        def command(with_encoder: str) -> list[str]:
            return render_command(source, partial, start_s, end_s, facecam, burned, with_encoder)

        with stage("encode", sink=timings, job_id=job_id):
            _encode(folder, partial, command, encoder)
        # ffmpeg can succeed and still write no picture, or stop early on a lost connection.
        info = media.probe(partial)
        if not info.has_video or info.duration_s < length_s - MAX_SHORTFALL_S:
            raise media.MediaError(
                f"{target.name} came out incomplete ({info.duration_s:.1f}s of {length_s:.1f}s)"
            )
        partial.replace(target)
