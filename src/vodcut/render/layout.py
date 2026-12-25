"""The 9:16 layouts, as ffmpeg commands. Pure: nothing here runs ffmpeg.

Two layouts, because streams switch between them, even within one VOD:
  * split  facecam on top, gameplay below. Needs to know where the facecam is.
  * full   the whole picture across the middle, over a blurred copy of itself. For
           full-camera scenes, and whenever the facecam position is not known.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vodcut.render.captions import HEIGHT, WIDTH

CAM_HEIGHT = 608  # 16:9 at full width, which is the usual facecam shape
GAME_HEIGHT = HEIGHT - CAM_HEIGHT

NETWORK_TIMEOUT_US = "30000000"  # give up on a silent connection instead of waiting for ever

ENCODERS: dict[str, list[str]] = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"],
}


@dataclass(frozen=True)
class Box:
    """Part of the picture, as fractions of its width and height.

    Fractions, not pixels, so a box measured on a 480p download also fits a 1080p one.
    """

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        inside = self.x >= 0 and self.y >= 0 and self.x + self.w <= 1 + 1e-9 and self.y + self.h <= 1 + 1e-9
        if not inside or self.w <= 0 or self.h <= 0:
            raise ValueError(f"box must lie inside the frame (fractions from 0 to 1), got {self}")


def _cover(width: int, height: int) -> str:
    """Scale to fill width x height completely, then trim what sticks out, centred."""
    return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"


def video_filter(facecam: Box | None, captions: str | None) -> str:
    """The filter graph from ``[0:v]`` to ``[out]``.

    ``captions`` is a bare file name and ffmpeg must run in its folder: a full Windows path
    inside a filter graph needs several levels of escaping and breaks on an apostrophe.
    """
    if captions is not None and not captions.replace(".", "").replace("-", "").isalnum():
        raise ValueError(f"captions must be a bare file name, got {captions!r}")
    if facecam is not None:
        crop = f"crop=w=iw*{facecam.w:g}:h=ih*{facecam.h:g}:x=iw*{facecam.x:g}:y=ih*{facecam.y:g}"
        graph = (
            "[0:v]split[a][b];"
            f"[a]{crop},{_cover(WIDTH, CAM_HEIGHT)}[cam];"
            f"[b]{_cover(WIDTH, GAME_HEIGHT)}[game];"
            "[cam][game]vstack"
        )
    else:
        graph = (
            "[0:v]split[a][b];"
            # Blur a small copy and enlarge it: the same look for a fraction of the work.
            f"[a]{_cover(WIDTH // 4, HEIGHT // 4)},boxblur=10,scale={WIDTH}:{HEIGHT}[back];"
            f"[b]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2[front];"
            "[back][front]overlay=x=(W-w)/2:y=(H-h)/2"
        )
    burn = f",subtitles=filename={captions}" if captions is not None else ""
    return f"{graph},setsar=1,format=yuv420p{burn}[out]"


def render_command(
    source: Path | str,
    target: Path,
    start_s: float,
    end_s: float,
    facecam: Box | None,
    captions: str | None,
    encoder: str,
) -> list[str]:
    """Cut ``[start_s, end_s)`` and render it.

    ``-ss`` before ``-i`` seeks by keyframe and then decodes up to the exact time, so it is
    both fast and accurate. It also resets time to 0, which is what the captions expect.
    ``source`` may be the URL of a stream: ffmpeg then fetches only the part it needs.
    """
    if end_s <= start_s:
        raise ValueError(f"empty clip: [{start_s}, {end_s})")
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; expected one of {sorted(ENCODERS)}")
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        *(["-rw_timeout", NETWORK_TIMEOUT_US] if isinstance(source, str) else []),
        "-ss", f"{start_s:.3f}", "-t", f"{end_s - start_s:.3f}", "-i", str(source),
        "-filter_complex", video_filter(facecam, captions),
        "-map", "[out]", "-map", "0:a:0?",
        *ENCODERS[encoder],
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        str(target),
    ]  # fmt: skip
