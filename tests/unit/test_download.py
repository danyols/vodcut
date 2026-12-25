"""VOD and chat download: command building and file handling, with a fake process runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from vodcut.ingest.download import (
    DownloadError,
    chat_command,
    download_chat,
    download_video,
    parse_video_id,
    stream_url,
    video_command,
    vod_lock,
    vod_paths,
)
from vodcut.ingest.media import MediaError

CHAT = {"comments": [{"content_offset_seconds": 1.5, "message": {"body": "hi"}}]}


@pytest.mark.parametrize(
    "text",
    [
        "123456",
        "v123456",
        " 123456 ",
        "https://www.twitch.tv/videos/123456",
        "https://www.twitch.tv/videos/123456?t=1h2m3s",
        "twitch.tv/videos/123456/",
        "https://m.twitch.tv/videos/123456",
    ],
)
def test_parse_video_id_accepts_ids_and_urls(text: str) -> None:
    assert parse_video_id(text) == "123456"


@pytest.mark.parametrize(
    "text",
    ["", "abc", "../123", "12 34", "--help", "https://www.twitch.tv/somebody", "https://evil.test/videos/1"],
)
def test_parse_video_id_rejects_anything_else(text: str) -> None:
    """The ID becomes a directory name and a command argument, so only digits may pass."""
    with pytest.raises(ValueError, match="not a Twitch VOD"):
        parse_video_id(text)


def test_video_command_runs_the_locked_yt_dlp_and_ignores_user_config() -> None:
    command = video_command("123", Path("out/video.mp4"), max_height=None)
    assert command[:3] == [sys.executable, "-m", "yt_dlp"]
    assert "--ignore-config" in command
    assert command[command.index("--format") + 1] == "best"
    assert command[-1] == "https://www.twitch.tv/videos/123"


def test_video_command_can_cap_the_resolution() -> None:
    command = video_command("123", Path("video.mp4"), max_height=480)
    assert command[command.index("--format") + 1] == "best[height<=480]/worst"


def test_video_command_escapes_percent_signs_in_the_path() -> None:
    """yt-dlp's --output is a template: a bare % in a directory name would be expanded."""
    command = video_command("123", Path("100%/video.mp4"), max_height=None)
    assert "100%%" in command[command.index("--output") + 1]


def test_a_missing_segment_fails_the_download() -> None:
    """yt-dlp skips missing segments by default, which moves everything after the gap."""
    assert "--abort-on-unavailable-fragments" in video_command("123", Path("v.mp4"), max_height=None)


def test_chat_command_never_prompts() -> None:
    command = chat_command("123", Path("chat.json"))
    assert command[:2] == ["TwitchDownloaderCLI", "chatdownload"]
    assert command[command.index("--id") + 1] == "123"
    assert command[command.index("--output") + 1] == "chat.json"
    assert command[command.index("--collision") + 1] == "Overwrite"  # the default is to ask


def no_op(path: Path) -> None:
    """The fake tool writes text, not video, so there are no timestamps to fix."""


class FakeTool:
    """Stands in for yt-dlp / TwitchDownloaderCLI: writes ``content`` to its --output."""

    def __init__(self, content: str | None, code: int = 0) -> None:
        self.content, self.code, self.calls = content, code, 0

    def __call__(self, args: list[str]) -> int:
        self.calls += 1
        if self.content is not None:
            Path(args[args.index("--output") + 1]).write_text(self.content, encoding="utf-8")
        return self.code


def test_video_lands_at_its_final_name_only_when_complete(tmp_path: Path) -> None:
    paths = vod_paths(tmp_path, "123")
    assert paths.video == tmp_path / "vods" / "123" / "video.mp4"
    with pytest.raises(DownloadError, match="exit code 1"):
        download_video("123", paths.video, run=FakeTool("half", code=1), finish=no_op)
    assert not paths.video.exists()
    assert download_video("123", paths.video, run=FakeTool("whole"), finish=no_op) is True
    assert paths.video.read_text() == "whole"
    assert [p.name for p in paths.video.parent.iterdir()] == ["video.mp4"]


def test_finished_downloads_are_not_repeated(tmp_path: Path) -> None:
    paths = vod_paths(tmp_path, "123")
    download_video("123", paths.video, run=FakeTool("v"), finish=no_op)
    download_chat("123", paths.chat, run=FakeTool(json.dumps(CHAT)))
    tool = FakeTool("other")
    assert download_video("123", paths.video, run=tool, finish=no_op) is False
    assert download_chat("123", paths.chat, run=tool) is False
    assert tool.calls == 0


def test_a_tool_that_reports_success_but_writes_nothing_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="wrote no file"):
        download_video("123", tmp_path / "video.mp4", run=FakeTool(None), finish=no_op)


@pytest.mark.parametrize("content", ["{not json", '{"unexpected": 1}'])
def test_unreadable_chat_is_rejected_at_download_time(tmp_path: Path, content: str) -> None:
    """The chat endpoint is unofficial. If its output changes, find out now, not in the eval."""
    chat = tmp_path / "chat.json"
    with pytest.raises(DownloadError, match="chat"):
        download_chat("123", chat, run=FakeTool(content))
    assert not chat.exists()


def test_a_missing_tool_says_where_to_get_it(tmp_path: Path) -> None:
    def missing(args: list[str]) -> int:
        raise FileNotFoundError(args[0])

    with pytest.raises(DownloadError, match=r"TwitchDownloaderCLI.*github\.com"):
        download_chat("123", tmp_path / "chat.json", run=missing)


def test_a_video_that_cannot_be_finished_is_not_accepted(tmp_path: Path) -> None:
    def broken(path: Path) -> None:
        raise MediaError("not a video")

    with pytest.raises(MediaError):
        download_video("123", tmp_path / "video.mp4", run=FakeTool("junk"), finish=broken)
    assert not (tmp_path / "video.mp4").exists()


def test_each_resolution_resumes_only_its_own_partial_file(tmp_path: Path) -> None:
    names: list[str] = []

    def interrupted(args: list[str]) -> int:
        names.append(Path(args[args.index("--output") + 1]).name)
        return 1

    for height in (None, 480):
        with pytest.raises(DownloadError):
            download_video("123", tmp_path / "video.mp4", height, run=interrupted, finish=no_op)
    assert len(set(names)) == 2


def test_a_second_download_of_the_same_vod_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "123"
    with vod_lock(folder), pytest.raises(DownloadError, match="already"), vod_lock(folder):
        pass
    with vod_lock(folder):  # released again
        pass


def test_an_unavailable_data_folder_is_not_blamed_on_the_tool(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    with pytest.raises(OSError) as caught:  # noqa: PT011 (which OSError depends on the platform)
        download_chat("123", blocker / "chat.json", run=FakeTool("{}"))
    assert "TwitchDownloaderCLI" not in str(caught.value)


def test_stream_url_asks_for_the_best_quality_and_returns_one_url() -> None:
    seen: list[str] = []

    def fake(args: list[str]) -> str:
        seen.extend(args)
        return "https://x.example/a.m3u8\n"

    assert stream_url("123", fake) == "https://x.example/a.m3u8"
    assert seen[seen.index("--format") + 1] == "best"
    assert "--get-url" in seen


def test_stream_url_of_an_expired_vod_says_what_to_do() -> None:
    with pytest.raises(DownloadError, match="without --hq"):
        stream_url("123", lambda args: "")
