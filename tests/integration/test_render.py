"""Render the fixture to 1080x1920 through real ffmpeg (libx264: works on any machine)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from vodcut.ingest import media
from vodcut.render.captions import Caption, ass_document
from vodcut.render.layout import Box, render_command

pytestmark = pytest.mark.integration


def render(video: Path, folder: Path, facecam: Box | None, captions: str | None) -> Path:
    out = folder / f"{'split' if facecam else 'full'}-{bool(captions)}.mp4"
    command = render_command(video.resolve(), out, 4.0, 7.0, facecam, captions, "libx264")
    subprocess.run(command, check=True, cwd=folder)
    return out


def first_frame(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        check=True,
        capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(1920, 1080).astype(np.int16)


@pytest.mark.parametrize("facecam", [None, Box(0.0, 0.2, 0.3, 0.3)])
def test_both_layouts_render_to_a_vertical_clip_of_the_right_length(
    fixture_video: Path, tmp_path: Path, facecam: Box | None
) -> None:
    info = media.probe(render(fixture_video, tmp_path, facecam, None))
    assert info.height == 1920
    assert info.duration_s == pytest.approx(3.0, abs=0.15)
    assert info.has_audio


def test_captions_change_only_the_lower_part_of_the_picture(fixture_video: Path, tmp_path: Path) -> None:
    folder = tmp_path / "it's a folder"  # an apostrophe and spaces, the usual filter breakers
    folder.mkdir()
    (folder / "captions.ass").write_text(ass_document([Caption(0, 3, "HELLO THERE")]), encoding="utf-8")
    plain = first_frame(render(fixture_video, folder, None, None))
    captioned = first_frame(render(fixture_video, folder, None, "captions.ass"))
    changed = np.flatnonzero((np.abs(plain - captioned) > 60).any(axis=1))
    assert len(changed) > 20
    assert changed.min() > 1920 / 2
