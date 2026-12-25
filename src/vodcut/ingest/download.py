"""Downloading a VOD (yt-dlp) and its chat replay (TwitchDownloaderCLI).

Files land in ``<data>/vods/<video_id>/``. Each tool writes to a ``.partial`` name that is
renamed once the tool has succeeded and the result has been checked, so a file under its
final name is always complete. That makes a download safe to repeat: finished files are
skipped, and yt-dlp resumes an interrupted one.

The chat replay comes from an unofficial Twitch endpoint that can change without notice,
so the log is parsed before it is accepted.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from vodcut.doctor import TWITCH_DOWNLOADER_URL
from vodcut.ingest import media
from vodcut.ingest.chat import load_chat

logger = logging.getLogger("vodcut.download")

MAX_START_S = 1.0  # one timeline bin; audio codecs start a few ms late, which is harmless
CONCURRENT_FRAGMENTS = 4  # a VOD is thousands of small segments; fetching one at a time is slow

# Runs a command and returns its exit code. Raises FileNotFoundError if it is not installed.
Runner = Callable[[list[str]], int]


class DownloadError(RuntimeError):
    """A download did not produce a usable file. The message says why."""


class ToolMissingError(DownloadError):
    """A program that downloads something is not installed."""


class VodBusyError(DownloadError):
    """Another process is downloading this VOD."""


@dataclass(frozen=True)
class VodPaths:
    video: Path
    chat: Path


def vod_paths(data_dir: Path, video_id: str) -> VodPaths:
    folder = data_dir / "vods" / video_id
    return VodPaths(video=folder / "video.mp4", chat=folder / "chat.json")


_VOD = re.compile(r"(?:(?:https?://)?(?:www\.|m\.)?twitch\.tv/videos/|v)?([0-9]+)/?(?:[?#].*)?")


def parse_video_id(text: str) -> str:
    """The numeric ID from a VOD ID or URL.

    Only digits get through: the ID becomes a directory name and part of a command.
    """
    match = _VOD.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"not a Twitch VOD ID or URL: {text!r}")
    return match.group(1)


# --- command builders -----------------------------------------------------------------


def video_command(video_id: str, output: Path, max_height: int | None) -> list[str]:
    """yt-dlp from this environment (so the locked version), whatever is on PATH.

    --ignore-config: a personal yt-dlp config must not change what an eval runs on.
    """
    quality = "best" if max_height is None else f"best[height<={max_height}]/worst"
    return [
        sys.executable, "-m", "yt_dlp",
        "--ignore-config", "--no-playlist",
        "--abort-on-unavailable-fragments",  # the default leaves the segment out and says nothing
        "--concurrent-fragments", str(CONCURRENT_FRAGMENTS),
        "--format", quality,
        "--output", str(output).replace("%", "%%"),  # --output is a template
        f"https://www.twitch.tv/videos/{video_id}",
    ]  # fmt: skip


def chat_command(video_id: str, output: Path) -> list[str]:
    # Without --collision the tool asks what to do about an existing file, and waits.
    return [
        "TwitchDownloaderCLI", "chatdownload",
        "--id", video_id,
        "--output", str(output),
        "--collision", "Overwrite",
    ]  # fmt: skip


# --- full quality, for rendering --------------------------------------------------------


def _capture(args: list[str]) -> str:
    done = subprocess.run(
        args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, check=False
    )
    return done.stdout if done.returncode == 0 else ""


def stream_url(video_id: str, capture: Callable[[list[str]], str] = _capture) -> str:
    """The address of a VOD in its best quality, which ffmpeg can seek in directly.

    It carries a temporary access token: do not log it.
    """
    found = capture([
        sys.executable, "-m", "yt_dlp",
        "--ignore-config", "--no-playlist", "--no-warnings", "--quiet",
        "--format", "best", "--get-url",
        f"https://www.twitch.tv/videos/{video_id}",
    ]).split()  # fmt: skip
    if len(found) != 1:
        raise DownloadError(
            f"could not get the full-quality stream of VOD {video_id} (it may have expired); "
            "render without --hq to use the downloaded file"
        )
    return found[0]


# --- one download at a time -------------------------------------------------------------


def _lock_file(descriptor: int) -> None:
    """Take an exclusive lock or raise OSError. The OS drops it if the process dies."""
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def vod_lock(folder: Path) -> Iterator[None]:
    """Hold a VOD's folder for one download.

    Two yt-dlp processes writing the same partial file can finish "successfully" with a
    file that is too long, so the second one is refused.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("w") as handle:
        try:
            _lock_file(handle.fileno())
        except OSError as exc:
            raise VodBusyError(f"another download is already using {folder}") from exc
        yield  # closing the file releases the lock


# --- runners --------------------------------------------------------------------------


def run_visible(args: list[str]) -> int:
    """Run a tool with its progress shown on stderr; stdout is reserved for our own JSON."""
    logger.info("running: %s", subprocess.list2cmdline(args))
    return subprocess.run(args, stdin=subprocess.DEVNULL, stdout=sys.stderr, check=False).returncode


# "[download]  12.3% of ~4GiB" from yt-dlp, "[STATUS] - Downloading 12%" from TwitchDownloaderCLI
_PERCENT = re.compile(r"\s*\[(?:download|STATUS)\][^%]*?(\d{1,3})(?:\.\d+)?%")


def run_with_percent(report: Callable[[int], None]) -> Runner:
    """A runner that also reports the percentage a tool prints. ``report`` may raise to stop it."""

    def run(args: list[str]) -> int:
        logger.info("running: %s", subprocess.list2cmdline(args))
        last = -1
        with subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            try:
                for line in process.stdout or ():  # a progress bar's \r also ends a line
                    found = _PERCENT.match(line)
                    if found is None:
                        sys.stderr.write(line)
                    elif int(found[1]) != last:
                        last = int(found[1])
                        report(last)
            except BaseException:
                process.kill()
                raise
            return process.wait()

    return run


def _fetch(tool: str, args: list[str], partial: Path, run: Runner) -> None:
    code = run(args)
    if code != 0:
        raise DownloadError(f"{tool} failed with exit code {code}; its own message is in the terminal")
    if not partial.is_file():
        raise DownloadError(f"{tool} reported success but wrote no file at {partial}")


def rebase_timestamps(path: Path) -> None:
    """Make the file's timestamps start at 0, if they do not already.

    Twitch's segments keep the clock of the live stream, so a joined fragmented MP4 can
    start at 60 s or so, and its reported duration then includes that gap. Everything
    downstream takes 0 as the start of the VOD. Needs free space for a second copy.
    """
    if media.probe(path).start_s <= MAX_START_S:
        return
    rebased = path.with_name(f"{path.stem}.rebased{path.suffix}")
    media.remux(path, rebased)
    rebased.replace(path)


def download_video(
    video_id: str,
    target: Path,
    max_height: int | None = None,
    run: Runner = run_visible,
    finish: Callable[[Path], None] = rebase_timestamps,
) -> bool:
    """Download the VOD to ``target``. Returns False if it was already there."""
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    # The resolution is in the name so that a resumed download never mixes two of them.
    partial = target.with_name(f"{target.stem}.{max_height or 'best'}.partial{target.suffix}")
    _fetch("yt-dlp", video_command(video_id, partial, max_height), partial, run)
    finish(partial)
    partial.replace(target)
    return True


def download_chat(video_id: str, target: Path, run: Runner = run_visible) -> bool:
    """Download the chat replay to ``target``. Returns False if it was already there."""
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.partial{target.suffix}")
    try:
        _fetch("TwitchDownloaderCLI", chat_command(video_id, partial), partial, run)
    except FileNotFoundError as exc:
        raise ToolMissingError(
            f"TwitchDownloaderCLI is not on PATH; get it from {TWITCH_DOWNLOADER_URL}, "
            "or use --no-chat to skip the chat replay"
        ) from exc
    try:
        messages = load_chat(partial)
    except ValueError as exc:  # includes malformed JSON
        raise DownloadError(f"the downloaded chat log {partial} is not usable: {exc}") from exc
    if not messages:
        logger.warning("the chat replay of VOD %s has no messages", video_id)
    partial.replace(target)
    return True
