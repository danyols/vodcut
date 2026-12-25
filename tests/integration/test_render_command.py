"""`vodcut render` on the fixture with a stand-in for speech recognition."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.config import RenderConfig
from vodcut.ingest import media
from vodcut.ingest.media import MediaError
from vodcut.names import save_names
from vodcut.render.captions import Word
from vodcut.render.render import choose_encoder, render_clip

pytestmark = pytest.mark.integration


def test_scores_then_renders_the_best_clip(
    fixture_video: Path, fixture_chat: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    shutil.copy(fixture_video, video)
    monkeypatch.setattr(cli, "load_transcriber", lambda *settings: lambda audio: [Word(0, 1, "hi")])
    seen: list[RenderConfig] = []

    def spy(*args: Any, **kwargs: Any) -> None:
        seen.append(args[4])
        render_clip(*args, **kwargs)

    monkeypatch.setattr(cli, "render_clip", spy)
    config = Path(__file__).parent.parent / "fixtures" / "fixture.toml"
    args = ["render", str(video), "--chat", str(fixture_chat), "--config", str(config)]
    result = CliRunner().invoke(cli.app, [*args, "--encoder", "libx264", "--facecam", "0,0,0.5,0.5"])
    assert result.exit_code == 0, result.output
    assert seen[0].facecam == (0.0, 0.0, 0.5, 0.5)
    (clip,) = json.loads(result.stdout)["clips"]
    path = Path(clip["file"])
    assert path.parent == tmp_path / "clips"
    assert clip["start_s"] < 18 < 20 < clip["end_s"]  # the planted highlight
    info = media.probe(path)
    assert info.height == 1920
    assert info.duration_s == pytest.approx(6.0, abs=0.15)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_a_failed_render_leaves_no_file(fixture_video: Path, tmp_path: Path) -> None:
    def broken(audio: object) -> list[Word]:
        raise RuntimeError("asr died")

    with pytest.raises(RuntimeError, match="asr died"):
        render_clip(fixture_video, 1.0, 3.0, tmp_path / "x.mp4", RenderConfig(), "libx264", broken)
    assert list(tmp_path.iterdir()) == []


def test_clip_audio_is_the_requested_stretch(fixture_video: Path) -> None:
    audio = media.decode_clip_audio(fixture_video, 18.0, 20.0)
    assert len(audio) == pytest.approx(32000, abs=400)
    quiet = media.decode_clip_audio(fixture_video, 5.0, 7.0)
    assert abs(audio).max() > 10 * abs(quiet).max()  # the planted burst is 20 times louder


def test_the_automatic_encoder_choice_produces_a_playable_clip(fixture_video: Path, tmp_path: Path) -> None:
    """NVENC where the machine has it, libx264 elsewhere: either way the clip must be right."""
    target = tmp_path / "x.mp4"
    render_clip(fixture_video, 1.0, 3.0, target, RenderConfig(), choose_encoder("auto"), None)
    info = media.probe(target)
    assert info.height == 1920
    assert info.duration_s == pytest.approx(2.0, abs=0.15)


def test_frame_writes_an_image_at_the_source_size(fixture_video: Path, tmp_path: Path) -> None:
    target = tmp_path / "f.png"
    result = CliRunner().invoke(cli.app, ["frame", str(fixture_video), "0:05", "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert media.probe_height(target) == media.probe(fixture_video).height


def test_frame_past_the_end_is_an_error(fixture_video: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli.app, ["frame", str(fixture_video), "9:00", "--out", str(tmp_path / "f.png")]
    )
    assert result.exit_code == 1
    assert "it ends at 30s" in result.output


def gray_frame(path: Path, at_s: float) -> Any:
    command = [
        "ffmpeg", "-v", "error", "-ss", str(at_s), "-i", str(path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]  # fmt: skip
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1920, 1080).astype(np.int16)


def test_captions_and_sound_are_in_time_with_the_clip(fixture_video: Path, tmp_path: Path) -> None:
    """The whole path: words -> captions -> burned into the finished clip, at the right moment."""
    plain, captioned = tmp_path / "plain.mp4", tmp_path / "captioned.mp4"
    cfg = RenderConfig()
    render_clip(fixture_video, 15.0, 23.0, plain, cfg, "libx264", None)
    render_clip(fixture_video, 15.0, 23.0, captioned, cfg, "libx264", lambda audio: [Word(2, 4, "HELLO")])

    def text_visible(at_s: float) -> bool:
        return bool((np.abs(gray_frame(plain, at_s) - gray_frame(captioned, at_s)) > 60).sum() > 2000)

    assert [text_visible(t) for t in (1.5, 2.5, 3.5, 4.5)] == [False, True, True, False]
    loud = media.decode_audio_db(captioned, hop_s=0.5)
    burst = np.flatnonzero(loud > loud.max() - 10)  # planted at 18-20 s, so 3-5 s into the clip
    assert (int(burst[0]), int(burst[-1])) == (6, 9)


def make(tmp_path: Path, name: str, *args: str) -> Path:
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)
    return path


def test_a_video_without_sound_renders_without_captions(fixture_video: Path, tmp_path: Path) -> None:
    video = make(tmp_path, "mute.mp4", "-i", str(fixture_video), "-an", "-c", "copy")
    result = CliRunner().invoke(cli.app, ["render", str(video), "--at", "1-3", "--encoder", "libx264"])
    assert result.exit_code == 0, result.output
    assert "no sound" in result.stderr
    assert len(json.loads(result.stdout)["clips"]) == 1


def test_a_file_without_a_picture_is_refused(fixture_video: Path, tmp_path: Path) -> None:
    audio = make(tmp_path, "a.m4a", "-i", str(fixture_video), "-vn", "-c", "copy")
    result = CliRunner().invoke(cli.app, ["render", str(audio), "--at", "1-3"])
    assert result.exit_code == 1
    assert "no picture" in result.output


def test_the_full_layout_keeps_all_of_a_very_tall_picture(tmp_path: Path) -> None:
    """White lines on the top and bottom edges must survive."""
    edges = "color=black:s=360x800:d=1,drawbox=0:0:360:20:white:fill,drawbox=0:780:360:20:white:fill"
    video = make(tmp_path, "tall.mp4", "-f", "lavfi", "-i", edges)
    target = tmp_path / "out.mp4"
    render_clip(video, 0.0, 1.0, target, RenderConfig(), "libx264", None)
    frame = gray_frame(target, 0.0)
    assert frame[10, 540] > 200
    assert frame[-10, 540] > 200


def test_no_picture_written_is_an_error_not_a_success(fixture_video: Path, tmp_path: Path) -> None:
    end = media.probe_duration(fixture_video)
    with pytest.raises(MediaError):
        media.save_frame(fixture_video, end - 0.001, tmp_path / "f.png")
    with pytest.raises(MediaError):
        render_clip(fixture_video, end - 0.002, end, tmp_path / "x.mp4", RenderConfig(), "libx264", None)
    assert list(tmp_path.iterdir()) == []


def test_an_encoder_that_fails_on_the_real_clip_is_replaced_by_libx264(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = media.run_in

    def no_nvenc(folder: Path, command: list[str]) -> None:
        if "h264_nvenc" in command:
            raise MediaError("OpenEncodeSessionEx failed: out of memory")
        real(folder, command)

    monkeypatch.setattr(media, "run_in", no_nvenc)
    target = tmp_path / "x.mp4"
    render_clip(fixture_video, 1.0, 2.0, target, RenderConfig(), "h264_nvenc", None)
    assert media.probe(target).height == 1920
    assert "libx264" in caplog.text


def test_a_dark_clip_is_skipped_unless_asked_for_by_time(
    fixture_video: Path, fixture_chat: Path, tmp_path: Path
) -> None:
    """Black out the picture over the planted highlight; the sound still makes it the top clip."""
    black = "drawbox=0:0:iw:ih:black:fill:enable='between(t,10,25)'"
    video = make(tmp_path, "video.mp4", "-i", str(fixture_video), "-vf", black, "-c:a", "copy")
    assert media.clip_dark_frac(video, 14.0, 20.0) == 1.0
    assert media.clip_dark_frac(video, 0.0, 6.0) == 0.0
    config = Path(__file__).parent.parent / "fixtures" / "fixture.toml"
    common = ["render", str(video), "--no-captions", "--encoder", "libx264", "--config", str(config)]
    auto = CliRunner().invoke(cli.app, [*common, "--chat", str(fixture_chat), "--top-k", "1"])
    assert auto.exit_code == 0, auto.output
    payload = json.loads(auto.stdout)
    assert any(s["start_s"] < 18 < 20 < s["end_s"] for s in payload["skipped_dark"])
    assert "dark" in auto.stderr
    for clip in payload["clips"]:
        assert media.clip_dark_frac(video, clip["start_s"], clip["end_s"]) <= 0.5
    by_time = CliRunner().invoke(cli.app, [*common, "--at", "14-20"])
    assert len(json.loads(by_time.stdout)["clips"]) == 1


def test_names_reach_speech_recognition(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def load(name: str, language: str | None, hotwords: str) -> Any:
        seen.append(hotwords)
        return lambda audio: [Word(0, 1, "hi")]

    monkeypatch.setattr(cli, "load_transcriber", load)
    args = ["render", str(fixture_video), "--at", "1-3", "--encoder", "libx264", "--out", str(tmp_path)]
    result = CliRunner().invoke(cli.app, [*args, "--names", "Marlon"])
    assert result.exit_code == 0, result.output
    assert seen[0].endswith(", Marlon")
    assert "lowkey" in seen[0]


def test_saved_names_are_used_for_the_streamers_vods(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "vods" / "123"
    folder.mkdir(parents=True)
    video = folder / "video.mp4"
    shutil.copy(fixture_video, video)
    (folder / "chat.json").write_text(json.dumps({"streamer": {"login": "jasontheween"}, "comments": []}))
    save_names(tmp_path, "jasontheween", ["Lacy", "core"])
    save_names(tmp_path, "someone", ["Wrong"])
    seen: list[str] = []

    def load(name: str, language: str | None, hotwords: str) -> Any:
        seen.append(hotwords)
        return lambda audio: []

    monkeypatch.setattr(cli, "load_transcriber", load)
    args = ["render", str(video), "--at", "1-2", "--encoder", "libx264", "--names", "CORE"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert seen[0].endswith(", Lacy, CORE")


def test_the_streamer_is_read_from_the_chat_log_that_was_given(
    fixture_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "vods" / "123"
    folder.mkdir(parents=True)
    shutil.copy(fixture_video, folder / "video.mp4")
    (folder / "chat.json").write_text(json.dumps({"streamer": {"login": "someone"}, "comments": []}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"streamer": {"login": "jasontheween"}, "comments": []}))
    save_names(tmp_path, "jasontheween", ["Lacy"])
    seen: list[str] = []

    def load(name: str, language: str | None, hotwords: str) -> Any:
        seen.append(hotwords)
        return lambda audio: []

    monkeypatch.setattr(cli, "load_transcriber", load)
    args = ["render", str(folder / "video.mp4"), "--chat", str(other), "--at", "1-2", "--encoder", "libx264"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert seen[0].endswith(", Lacy")
