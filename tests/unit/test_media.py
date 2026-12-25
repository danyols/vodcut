"""Pure parts of media ingest: command builders and output parsers. No ffmpeg needed."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from vodcut.ingest import media
from vodcut.ingest.media import MediaError
from vodcut.scorers.audio_rms import SILENCE_DBFS

# Verbatim output of the scene command from ffmpeg 9.0.2.
SCENE_OUTPUT = """frame:0    pts:0       pts_time:0
lavfi.scene_score=0.000000
frame:1    pts:1       pts_time:0.5
lavfi.scene_score=0.091122
frame:2    pts:2       pts_time:1
lavfi.scene_score=0.705056
"""


# --- duration -------------------------------------------------------------------------


def test_parse_duration() -> None:
    assert media.parse_duration('{"format": {"duration": "6.000000"}}') == 6.0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "{}",
        '{"format": {}}',
        '{"format": {"duration": "N/A"}}',
        '{"format": {"duration": "-1"}}',
    ],
)
def test_parse_duration_rejects_unusable_output(text: str) -> None:
    with pytest.raises(MediaError, match="duration"):
        media.parse_duration(text)


def test_duration_command_asks_ffprobe_for_json() -> None:
    cmd = media.duration_command(Path("a b.mp4"))
    assert cmd[0] == "ffprobe"
    assert cmd[-1] == "a b.mp4"  # one argument, spaces intact: no shell is involved
    assert "json" in cmd


# --- audio ----------------------------------------------------------------------------


def test_audio_command_decodes_to_mono_16bit_pcm_on_stdout() -> None:
    cmd = media.audio_command(Path("in.mp4"), sample_rate=16000)
    assert cmd[0] == "ffmpeg"
    assert "-nostdin" in cmd
    assert cmd[cmd.index("-i") + 1] == "in.mp4"
    assert "-vn" in cmd  # do not decode video just to get audio
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert cmd[cmd.index("-f") + 1] == "s16le"
    assert cmd[-1] == "-"


def pcm(*levels: int, samples_each: int) -> bytes:
    """Constant-amplitude square wave blocks, one per level."""
    blocks = [np.tile(np.array([level, -level], dtype="<i2"), samples_each // 2) for level in levels]
    return np.concatenate(blocks).tobytes()


def test_pcm_db_per_hop_gives_one_value_per_hop() -> None:
    stream = io.BytesIO(pcm(32767, 16384, 0, samples_each=100))
    db = media.pcm_db_per_hop(stream.read, samples_per_hop=100)
    np.testing.assert_allclose(db, [0.0, -6.02, SILENCE_DBFS], atol=0.01)


def test_pcm_db_per_hop_keeps_a_partial_last_hop() -> None:
    stream = io.BytesIO(pcm(32767, samples_each=100) + pcm(32767, samples_each=40))
    assert len(media.pcm_db_per_hop(stream.read, samples_per_hop=100)) == 2


def test_pcm_db_per_hop_handles_short_reads() -> None:
    """A pipe returns whatever is available, not what was asked for."""
    data = pcm(32767, 16384, samples_each=100)
    stream = io.BytesIO(data)

    def stingy_read(size: int) -> bytes:
        return stream.read(min(size, 7))

    db = media.pcm_db_per_hop(stingy_read, samples_per_hop=100)
    np.testing.assert_allclose(db, [0.0, -6.02], atol=0.01)


def test_pcm_db_per_hop_ignores_a_dangling_odd_byte() -> None:
    stream = io.BytesIO(pcm(32767, samples_each=100) + b"\x01")
    assert len(media.pcm_db_per_hop(stream.read, samples_per_hop=100)) == 1


def test_pcm_db_per_hop_empty_stream() -> None:
    assert media.pcm_db_per_hop(io.BytesIO(b"").read, samples_per_hop=100).shape == (0,)


# --- scene ----------------------------------------------------------------------------


def test_scene_command_downscales_and_drops_frames_before_scoring() -> None:
    cmd = media.scene_command(Path("in.mp4"), fps=2.0, width=160)
    assert "-an" in cmd
    filters = cmd[cmd.index("-vf") + 1]
    assert filters.index("fps=2") < filters.index("scale=160") < filters.index("select=")
    assert "metadata=print:file=-" in filters
    assert cmd[-3:] == ["-f", "null", "-"]


def test_parse_scene_output() -> None:
    assert media.parse_scene_output(SCENE_OUTPUT) == [(0.0, 0.0), (0.5, 0.091122), (1.0, 0.705056)]


def test_parse_scene_output_ignores_noise_and_incomplete_records() -> None:
    text = (
        "garbage\nframe:0 pts:0 pts_time:1.5\nsomething else\n"
        "lavfi.scene_score=0.5\nframe:1 pts:1 pts_time:2\n"
    )
    assert media.parse_scene_output(text) == [(1.5, 0.5)]


def test_parse_scene_output_empty() -> None:
    assert media.parse_scene_output("") == []


# --- errors ---------------------------------------------------------------------------


def test_missing_file_is_reported_before_ffmpeg_is_run(tmp_path: Path) -> None:
    with pytest.raises(MediaError, match="does not exist"):
        media.probe_duration(tmp_path / "nope.mp4")


def test_dark_frac_counts_frames_that_are_almost_all_dark() -> None:
    frames = np.full((4, 10, 10), 200, dtype=np.uint8)
    frames[0] = 5  # all dark
    frames[1] = 5
    frames[1, 0, :3] = 255  # 3% lit, like a chat overlay on a black picture: still dark
    frames[2, :8] = 5  # 20% lit: a dim picture, not a black one
    assert media.dark_frac(frames) == 0.5


def test_dark_frac_of_no_frames_is_dark() -> None:
    assert media.dark_frac(np.zeros((0, 10, 10), dtype=np.uint8)) == 1.0
