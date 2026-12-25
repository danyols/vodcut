"""Twitch's fragmented MP4 segments keep the live stream's clock.

Seen on a real 148 s download: timestamps began at 62 s and ffprobe reported 211 s, which
would have changed k, the random baseline and the last minute of every signal.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from vodcut.ingest import media
from vodcut.ingest.download import rebase_timestamps

pytestmark = pytest.mark.integration


@pytest.fixture
def offset_video(fixture_video: Path, tmp_path: Path) -> Path:
    """The fixture as yt-dlp would deliver it: fMP4 HLS segments joined end to end."""
    hls = tmp_path / "hls"
    hls.mkdir()
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(fixture_video), "-c", "copy",
        "-output_ts_offset", "62", "-f", "hls", "-hls_time", "10", "-hls_list_size", "0",
        "-hls_segment_type", "fmp4", "-hls_segment_filename", "part%03d.m4s", "list.m3u8",
    ]  # fmt: skip
    subprocess.run(command, check=True, cwd=hls)
    path = tmp_path / "vod" / "video.mp4"
    path.parent.mkdir()
    parts = [hls / "init.mp4", *sorted(hls.glob("part*.m4s"))]
    path.write_bytes(b"".join(part.read_bytes() for part in parts))
    return path


def test_rebasing_restores_the_true_length_and_keeps_the_content(offset_video: Path) -> None:
    before = media.probe(offset_video)
    assert before.start_s == pytest.approx(62.0, abs=0.2)
    assert before.duration_s > 85.0  # the bug: 30 s of video reported as ~92 s
    rebase_timestamps(offset_video)
    after = media.probe(offset_video)
    assert after.start_s == pytest.approx(0.0, abs=0.2)
    assert after.duration_s == pytest.approx(30.0, abs=0.2)
    assert after.has_audio
    assert after.has_video
    loudness = media.decode_audio_db(offset_video, hop_s=1.0)
    assert loudness[18:20].min() > loudness[2:17].max() + 20.0  # the planted burst has not moved
    assert [p.name for p in offset_video.parent.iterdir()] == ["video.mp4"]


def test_a_normal_file_is_left_alone(fixture_video: Path, tmp_path: Path) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(fixture_video.read_bytes())
    rebase_timestamps(path)
    assert path.read_bytes() == fixture_video.read_bytes()
