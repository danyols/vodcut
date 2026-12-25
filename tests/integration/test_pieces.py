"""A clip made from a stream's pieces starts exactly where it should, also next to a boundary."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from vodcut.config import RenderConfig
from vodcut.ingest import media
from vodcut.ingest.pieces import fetch_stretch, parse_playlist
from vodcut.render import render
from vodcut.render.captions import Word

RATE = 16000
URL = "https://x.example/index.m3u8"


@pytest.fixture(scope="module")
def stream(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """12 s of noise and test picture as 2 s pieces, on a live stream's clock (starts at 60 s)."""
    folder = tmp_path_factory.mktemp("stream")
    subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=12",
            "-f", "lavfi", "-i", "anoisesrc=seed=1:duration=12:sample_rate=48000:amplitude=0.3",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-c:a", "aac",
            "-output_ts_offset", "60", "-hls_time", "2", "-hls_playlist_type", "vod", "index.m3u8",
        ],
        cwd=folder, check=True, timeout=60,
    )  # fmt: skip
    listing = [str(p.name) for p in sorted(folder.glob("*.ts"))]
    (folder / "whole.ts").write_bytes(b"".join((folder / name).read_bytes() for name in listing))
    media.remux(folder / "whole.ts", folder / "whole.mkv")  # how a full download is made
    return folder


def getter(folder: Path) -> Callable[[str], bytes]:
    return lambda url: (folder / url.rsplit("/", 1)[1]).read_bytes()


def delay_s(whole: npt.NDArray[np.float32], part: npt.NDArray[np.float32]) -> float:
    size = len(whole) + len(part)
    match = np.fft.irfft(np.fft.rfft(whole, size) * np.conj(np.fft.rfft(part, size)), size)
    return float(np.argmax(match[: len(whole)])) / RATE


@pytest.mark.parametrize("start_s", [0.0, 3.0, 3.99, 4.0, 4.01, 4.05, 6.5, 9.95])
def test_the_stretch_is_the_same_moment_as_in_the_whole_file(
    stream: Path, tmp_path: Path, start_s: float
) -> None:
    part, offset_s = fetch_stretch(URL, start_s, start_s + 1.5, tmp_path, getter(stream))
    whole = media.decode_clip_audio(stream / "whole.mkv", 0, 12)
    sound = media.decode_clip_audio(part, offset_s, offset_s + 1.5)
    assert delay_s(whole, sound) == pytest.approx(start_s, abs=0.06)
    assert [p.name for p in tmp_path.iterdir()] == [part.name]


def test_only_the_pieces_that_are_needed_are_fetched(stream: Path, tmp_path: Path) -> None:
    asked: list[str] = []

    def get(url: str) -> bytes:
        asked.append(url)
        return getter(stream)(url)

    fetch_stretch(URL, 5.0, 6.0, tmp_path, get)
    playlist = parse_playlist((stream / "index.m3u8").read_text(), URL)
    assert len(playlist.pieces) == 6
    assert len(asked) - 1 <= 3


def test_captions_are_made_from_the_sound_that_is_in_the_clip(
    stream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once, the captions came from the local file and the clip from the stream, 10 s apart."""
    heard: list[npt.NDArray[np.float32]] = []

    def transcribe(audio: npt.NDArray[np.float32]) -> list[Word]:
        heard.append(audio)
        return [Word(0.2, 1.0, "HELLO")]

    real = fetch_stretch
    monkeypatch.setattr(
        render,
        "fetch_stretch",
        lambda url, start_s, end_s, folder: real(url, start_s, end_s, folder, getter(stream)),
    )
    target = tmp_path / "clip.mp4"
    missing = tmp_path / "not-there.mp4"
    render.render_clip(missing, 4.01, 6.51, target, RenderConfig(), "libx264", transcribe, picture_url=URL)
    sound = media.decode_clip_audio(target, 0, 2.5)
    assert delay_s(np.concatenate([np.zeros(RATE, np.float32), heard[0]]), sound[:RATE]) == pytest.approx(
        1.0, abs=0.06
    )
    whole = media.decode_clip_audio(stream / "whole.mkv", 0, 12)
    assert delay_s(whole, sound[:RATE]) == pytest.approx(4.01, abs=0.06)
