"""Reading media with ffmpeg/ffprobe: duration, audio loudness, scene-change scores.

Layout of this module, the same as doctor.py:
  * command builders: pure functions returning an argument list (unit-tested)
  * parsers: pure functions over ffmpeg's output (unit-tested)
  * runners at the bottom: the only code that starts a process (integration-tested)

Commands are always argument lists, never a shell string, so a path with spaces or
quotes is one argument and cannot be misread as several, or as shell syntax.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vodcut.core import FloatArray
from vodcut.scorers.audio_rms import rms_dbfs

BYTES_PER_SAMPLE = 2  # 16-bit mono
SAMPLE_W, SAMPLE_H = 64, 36  # size of the tiny gray frames used to spot a dark picture
DARK_LEVEL = 32  # gray level (0-255) below which a pixel looks black
DARK_AREA = 0.95  # share of dark pixels that makes a frame dark; the rest may be a chat overlay


class MediaError(RuntimeError):
    """ffmpeg/ffprobe could not do what was asked. The message says why."""


# --- command builders -----------------------------------------------------------------


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    has_audio: bool
    has_video: bool
    start_s: float = 0.0  # timestamp of the first sample; not 0 in some Twitch downloads
    height: int | None = None


def duration_command(path: Path) -> list[str]:
    """Ask ffprobe for the duration and the type of each stream, as JSON."""
    return [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,start_time:stream=codec_type,height",
        "-of", "json", str(path),
    ]  # fmt: skip


def remux_command(source: Path, target: Path) -> list[str]:
    """Copy the first video and audio track into a new file whose timestamps start at 0.

    No re-encode (``-c copy``), so it is limited by disk speed and loses nothing. The
    ``?`` makes each track optional.
    """
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-map", "0:v:0?", "-map", "0:a:0?", "-c", "copy",
        str(target),
    ]  # fmt: skip


def audio_command(path: Path, sample_rate: int) -> list[str]:
    """Decode the audio track to raw mono 16-bit PCM on stdout.

    16 kHz mono is plenty for loudness and is also what whisper wants. ``-vn`` skips
    video decoding entirely, which is most of the cost of reading a VOD.

    ``aresample=async=1`` fills gaps in the timestamps with silence. Raw PCM carries no
    timestamps, so without it a missing segment would move all later audio earlier.
    """
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vn", "-af", "aresample=async=1:first_pts=0",
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "-",
    ]  # fmt: skip


def clip_audio_command(path: Path, start_s: float, end_s: float, sample_rate: int) -> list[str]:
    """Like audio_command, for one stretch of the file."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{end_s - start_s:.3f}", "-i", str(path),
        "-vn", "-af", "aresample=async=1:first_pts=0",
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "-",
    ]  # fmt: skip


def frame_command(path: Path, at_s: float, target: Path) -> list[str]:
    """One frame as an image, with grid lines at every tenth of the width and height.

    The lines are a ruler for reading off a facecam position as fractions of the frame.
    """
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{at_s:.3f}", "-i", str(path),
        "-frames:v", "1", "-vf", "drawgrid=w=iw/10:h=ih/10:t=1:c=yellow@0.8",
        str(target),
    ]  # fmt: skip


def gray_command(path: Path, start_s: float, end_s: float, fps: float = 2.0) -> list[str]:
    """One stretch of the picture as tiny raw gray frames on stdout."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{end_s - start_s:.3f}", "-i", str(path),
        "-an", "-vf", f"fps={fps:g},scale={SAMPLE_W}:{SAMPLE_H}:out_range=full,format=gray",
        "-f", "rawvideo", "-",
    ]  # fmt: skip


def scene_command(path: Path, fps: float, width: int) -> list[str]:
    """Print a scene-change score for each sampled frame.

    The filter order matters: drop to ``fps`` frames per second first, then shrink to
    ``width`` pixels, and only then compare frames, so the comparison touches a tiny
    fraction of the pixels. A cut is just as visible at 160 pixels wide.

    What this does NOT save is decoding: ffmpeg still decodes every frame of the source
    to produce the few it keeps, and that is expected to dominate on a real 1080p60 VOD.
    Not yet measured; BENCHMARKS.md (M5) is where it gets a number, and where keyframe-only
    or hardware decoding would be compared.
    """
    filters = f"fps={fps:g},scale={width}:-2,select='gte(scene,0)',metadata=print:file=-"
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-an", "-vf", filters,
        "-f", "null", "-",
    ]  # fmt: skip


# --- parsers --------------------------------------------------------------------------


def dark_frac(frames: npt.NDArray[np.uint8]) -> float:
    """Share of the frames (count, height, width) that are almost entirely dark."""
    if len(frames) == 0:
        return 1.0  # no picture at all
    dark_area = (frames < DARK_LEVEL).mean(axis=(1, 2))
    return float((dark_area >= DARK_AREA).mean())


def parse_duration(ffprobe_json: str) -> float:
    try:
        duration = float(json.loads(ffprobe_json)["format"]["duration"])
    except (ValueError, KeyError, TypeError) as exc:
        raise MediaError(f"could not read a duration from ffprobe output: {ffprobe_json[:200]!r}") from exc
    if not duration > 0:
        raise MediaError(f"ffprobe reported a non-positive duration: {duration}")
    return duration


def parse_probe(ffprobe_json: str) -> MediaInfo:
    """Duration plus which kinds of stream the file has.

    Knowing up front that a file has no audio (or no video) lets the pipeline drop the
    signals that need it, instead of failing halfway through a decode.
    """
    duration = parse_duration(ffprobe_json)
    data = json.loads(ffprobe_json)
    try:
        start = float(data["format"].get("start_time", 0.0))
    except (TypeError, ValueError):  # ffprobe writes "N/A" when it does not know
        start = 0.0
    streams = data.get("streams") or []
    kinds = {stream.get("codec_type") for stream in streams if isinstance(stream, dict)}
    heights = [stream["height"] for stream in streams if isinstance(stream, dict) and "height" in stream]
    return MediaInfo(
        duration_s=duration,
        has_audio="audio" in kinds,
        has_video="video" in kinds,
        start_s=start,
        height=heights[0] if heights else None,
    )


def pcm_db_per_hop(read: Callable[[int], bytes], samples_per_hop: int) -> FloatArray:
    """Loudness (dBFS) of each hop of a raw 16-bit little-endian mono PCM stream.

    ``read(n)`` returns up to n bytes and b"" at end of stream, like a pipe's read. The
    stream is consumed one hop at a time, so memory use is constant however long the VOD.
    """
    hop_bytes = samples_per_hop * BYTES_PER_SAMPLE
    levels: list[float] = []
    while True:
        buffer = bytearray()
        while len(buffer) < hop_bytes:  # a pipe may hand back less than was asked for
            chunk = read(hop_bytes - len(buffer))
            if not chunk:
                break
            buffer.extend(chunk)
        usable = len(buffer) - len(buffer) % BYTES_PER_SAMPLE
        if usable == 0:
            break
        levels.append(rms_dbfs(np.frombuffer(bytes(buffer[:usable]), dtype="<i2")))
        if len(buffer) < hop_bytes:
            break
    return np.array(levels, dtype=np.float64)


# ffmpeg prints times with %g, so tiny values come out as "1e-05" and can be negative.
_PTS_TIME = re.compile(r"pts_time:(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)")
_SCENE_SCORE = re.compile(r"lavfi\.scene_score=([0-9.]+)")


def parse_scene_output(text: str) -> list[tuple[float, float]]:
    """(time_s, scene_score) per frame, from the output of ``scene_command``.

    Each frame is two lines: one with ``pts_time:<t>``, then ``lavfi.scene_score=<s>``.
    """
    frames: list[tuple[float, float]] = []
    pending_time: float | None = None
    for line in text.splitlines():
        time_match = _PTS_TIME.search(line)
        if time_match:
            try:
                pending_time = float(time_match.group(1))
            except ValueError:  # e.g. "1.2.3": skip this frame, keep the rest
                pending_time = None
            continue
        score_match = _SCENE_SCORE.search(line)
        if score_match and pending_time is not None:
            frames.append((pending_time, float(score_match.group(1))))
            pending_time = None
    return frames


# --- runners --------------------------------------------------------------------------


def _first_lines(text: str, count: int = 3) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[:count])


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise MediaError(f"{path} does not exist or is not a file")


def hide_urls(text: str) -> str:
    """Stream URLs contain an access token, so they must not reach logs or error messages."""
    return re.sub(r"https?://[^\s'\"]+?(?=:?(?:[\s'\"]|$))", "<url>", text)


def _run(command: list[str], cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise MediaError(f"{command[0]} is not on PATH; run `vodcut doctor`") from exc
    if proc.returncode != 0:
        reason = hide_urls(_first_lines(proc.stderr)) or f"exit code {proc.returncode}"
        raise MediaError(f"{command[0]} failed: {reason}")
    return proc.stdout


def probe(path: Path) -> MediaInfo:
    _require_file(path)
    return parse_probe(_run(duration_command(path)))


def probe_duration(path: Path) -> float:
    return probe(path).duration_s


def decode_audio_db(path: Path, hop_s: float, sample_rate: int = 16000) -> FloatArray:
    """Loudness of each ``hop_s`` of the file's audio, streamed through a pipe."""
    _require_file(path)
    samples_per_hop = max(1, round(hop_s * sample_rate))
    # stderr goes to a file, not a pipe: if ffmpeg filled an unread stderr pipe while we
    # were busy reading stdout, both processes would wait on each other forever.
    with tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.Popen(
                audio_command(path, sample_rate),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr,
            )
        except FileNotFoundError as exc:
            raise MediaError("ffmpeg is not on PATH; run `vodcut doctor`") from exc
        try:
            if proc.stdout is None:  # cannot happen with stdout=PIPE; keeps the type checker honest
                raise MediaError("ffmpeg produced no stdout pipe")
            levels = pcm_db_per_hop(proc.stdout.read, samples_per_hop)
        except BaseException:
            proc.kill()  # do not leave ffmpeg decoding a multi-hour file nobody is reading
            raise
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            returncode = proc.wait()
        if returncode != 0:
            stderr.seek(0)
            reason = _first_lines(stderr.read().decode("utf-8", errors="replace"))
            raise MediaError(f"ffmpeg failed while decoding audio: {reason or f'exit code {returncode}'}")
    return levels


def scene_frames(path: Path, fps: float, width: int = 160) -> list[tuple[float, float]]:
    _require_file(path)
    return parse_scene_output(_run(scene_command(path, fps, width)))


def remux(source: Path, target: Path) -> None:
    _require_file(source)
    _run(remux_command(source, target))


def run_in(folder: Path, command: list[str]) -> None:
    """Run an ffmpeg command with ``folder`` as its working directory."""
    _run(command, cwd=folder)


def _run_bytes(command: list[str], doing: str) -> bytes:
    try:
        proc = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg is not on PATH; run `vodcut doctor`") from exc
    if proc.returncode != 0:
        reason = _first_lines(proc.stderr.decode("utf-8", errors="replace"))
        raise MediaError(f"ffmpeg failed while {doing}: {reason}")
    return proc.stdout


def clip_dark_frac(path: Path, start_s: float, end_s: float) -> float:
    """How much of a clip has a dark picture, from 0 to 1."""
    _require_file(path)
    raw = _run_bytes(gray_command(path, start_s, end_s), "checking a clip's picture")
    return dark_frac(np.frombuffer(raw, dtype=np.uint8).reshape(-1, SAMPLE_H, SAMPLE_W))


def decode_clip_audio(
    path: Path, start_s: float, end_s: float, sample_rate: int = 16000
) -> npt.NDArray[np.float32]:
    """One stretch of the audio as mono samples in [-1, 1]. Meant for clips, not whole VODs."""
    _require_file(path)
    command = clip_audio_command(path, start_s, end_s, sample_rate)
    raw = _run_bytes(command, "decoding clip audio")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def probe_height(path: Path) -> int | None:
    """Height in pixels. Unlike ``probe``, also works on an image, which has no duration."""
    _require_file(path)
    streams = json.loads(_run(duration_command(path))).get("streams") or []
    return next((int(stream["height"]) for stream in streams if "height" in stream), None)


def save_frame(path: Path, at_s: float, target: Path) -> None:
    _require_file(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".partial-{target.name}")
    _run(frame_command(path, at_s, partial))
    if not partial.is_file():  # ffmpeg calls it a success when there was no frame to write
        raise MediaError(f"{path} has no picture at {at_s:.2f}s")
    partial.replace(target)
