"""Choosing and fetching the pieces of a full-quality VOD."""

from __future__ import annotations

import http.client
import io
import urllib.request
from typing import Any

import pytest

from vodcut.ingest.download import DownloadError
from vodcut.ingest.pieces import Piece, http_get, parse_playlist, pieces_for

BASE = "https://x.example/vod/index.m3u8?token=secret"
TEXT = "#EXTM3U\n#EXTINF:10.000,\n0.ts\n#EXTINF:11.5,\n1-muted.ts\n#EXTINF:4,live\n2.ts\n"


def test_pieces_follow_each_other_in_time() -> None:
    playlist = parse_playlist(TEXT, BASE)
    assert playlist.header_url is None
    assert playlist.pieces == (
        Piece(0.0, 10.0, "https://x.example/vod/0.ts"),
        Piece(10.0, 21.5, "https://x.example/vod/1-muted.ts"),
        Piece(21.5, 25.5, "https://x.example/vod/2.ts"),
    )


def test_the_header_of_fragmented_mp4_is_found() -> None:
    text = '#EXTM3U\n#EXT-X-MAP:URI="init-0.mp4"\n#EXTINF:10,\n0.mp4\n'
    assert parse_playlist(text, BASE).header_url == "https://x.example/vod/init-0.mp4"


@pytest.mark.parametrize(
    "text",
    [
        "#EXTM3U\n",
        '#EXT-X-MAP:URI="a.mp4"\n#EXTINF:10,\n0.mp4\n#EXT-X-MAP:URI="b.mp4"\n#EXTINF:10,\n1.mp4\n',
    ],
)
def test_a_playlist_that_would_be_joined_wrongly_is_refused(text: str) -> None:
    with pytest.raises(DownloadError, match="playlist"):
        parse_playlist(text, BASE)


def test_a_time_next_to_a_piece_boundary_takes_the_pieces_on_both_sides() -> None:
    pieces = [Piece(i * 10.0, i * 10.0 + 10, str(i)) for i in range(6)]
    assert [p.url for p in pieces_for(pieces, 25, 35)] == ["2", "3"]
    assert [p.url for p in pieces_for(pieces, 19.99, 30)] == ["1", "2", "3"]
    assert [p.url for p in pieces_for(pieces, 20.01, 28)] == ["1", "2"]
    assert [p.url for p in pieces_for(pieces, 0, 5)] == ["0"]


@pytest.mark.parametrize("start_s", [60.0, 60.5, 100.0])
def test_a_time_after_the_end_is_an_error(start_s: float) -> None:
    with pytest.raises(DownloadError, match="nothing at"):
        pieces_for([Piece(i * 10.0, i * 10.0 + 10, str(i)) for i in range(6)], start_s, start_s + 30)


def test_a_broken_connection_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Any] = [OSError("reset"), http.client.IncompleteRead(b"half"), io.BytesIO(b"data")]

    def urlopen(url: str, timeout: float) -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert http_get("https://x.example/0.ts", sleep=lambda s: None) == b"data"


def test_giving_up_does_not_reveal_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> Any:
        calls.append(url)
        raise OSError(f"cannot reach {url}")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(DownloadError) as failure:
        http_get(BASE, sleep=lambda s: None)
    assert "secret" not in str(failure.value)
    assert len(calls) == 3


def test_only_https_is_opened() -> None:
    with pytest.raises(DownloadError, match="https"):
        http_get("file:///C:/secret.txt")
