"""Fetching one stretch of a VOD in full quality.

Twitch serves a VOD as a playlist of pieces of about 10 s. The pieces that cover the stretch are
downloaded and joined into a small local file. ffmpeg can seek in the playlist by itself, but
when the wanted time was close to where a piece begins, it started a whole piece too early
(DECISIONS.md D35).
"""

from __future__ import annotations

import http.client
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

from vodcut.ingest import media
from vodcut.ingest.download import DownloadError

MARGIN_S = 1.0  # a piece's first picture can be a few frames away from where the playlist puts it
TIMEOUT_S = 30.0
TRIES = 3
AT_ONCE = 4

Get = Callable[[str], bytes]


@dataclass(frozen=True)
class Piece:
    start_s: float
    end_s: float
    url: str


@dataclass(frozen=True)
class Playlist:
    pieces: tuple[Piece, ...]
    header_url: str | None  # fragmented MP4 pieces cannot be read without it; MPEG-TS has none


def parse_playlist(text: str, base_url: str) -> Playlist:
    pieces: list[Piece] = []
    header_url: str | None = None
    start_s = length_s = 0.0
    for line in (raw.strip() for raw in text.splitlines()):
        if line.startswith("#EXTINF:"):
            length_s = float(line.removeprefix("#EXTINF:").split(",")[0])
        elif line.startswith("#EXT-X-MAP:"):
            found = re.search(r'URI="([^"]+)"', line)
            if found is None or (header_url is not None and pieces):
                raise DownloadError("this VOD's playlist has a form vodcut does not know")
            header_url = urljoin(base_url, found[1])
        elif line and not line.startswith("#"):
            pieces.append(Piece(start_s, start_s + length_s, urljoin(base_url, line)))
            start_s += length_s
    if not pieces:
        raise DownloadError("this VOD's playlist lists no video")
    return Playlist(tuple(pieces), header_url)


def pieces_for(pieces: Sequence[Piece], start_s: float, end_s: float) -> list[Piece]:
    """The pieces covering ``[start_s, end_s)``, with a little to spare on both sides."""
    wanted = [p for p in pieces if p.end_s > start_s - MARGIN_S and p.start_s < end_s + MARGIN_S]
    if not wanted or wanted[-1].end_s <= start_s:
        raise DownloadError(f"the full-quality VOD has nothing at {start_s:.0f}s")
    return wanted


def http_get(url: str, sleep: Callable[[float], None] = time.sleep) -> bytes:
    if not url.startswith("https://"):
        raise DownloadError("the full-quality VOD is not at an https address")
    for tries_left in reversed(range(TRIES)):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as reply:  # noqa: S310
                return bytes(reply.read())
        except (OSError, http.client.HTTPException) as exc:  # OSError includes HTTP errors and timeouts
            if not tries_left:
                # Without the address: it can carry an access token.
                raise DownloadError(
                    f"could not fetch part of the full-quality VOD: {media.hide_urls(str(exc))}"
                ) from None
            sleep(1.0)
    raise AssertionError("unreachable")


def fetch_stretch(
    playlist_url: str, start_s: float, end_s: float, folder: Path, get: Get = http_get
) -> tuple[Path, float]:
    """Download the pieces covering ``[start_s, end_s)`` into ``folder``.

    Returns the file and where in it ``start_s`` is.
    """
    playlist = parse_playlist(get(playlist_url).decode("utf-8"), playlist_url)
    wanted = pieces_for(playlist.pieces, start_s, end_s)
    urls = [piece.url for piece in wanted]
    if playlist.header_url is not None:
        urls.insert(0, playlist.header_url)
    joined = folder / "pieces.bin"
    with ThreadPoolExecutor(AT_ONCE) as pool, joined.open("wb") as out:
        for data in pool.map(get, urls):
            out.write(data)
    # The pieces keep the clock of the live stream. In the new file, time starts at 0.
    stretch = folder / "stretch.mkv"
    media.remux(joined, stretch)
    joined.unlink()
    return stretch, start_s - wanted[0].start_s
