from __future__ import annotations

import json
from pathlib import Path

import pytest

from vodcut.ingest.chat import ChatMessage, load_chat, parse_chat

TWITCH_DOWNLOADER = {
    "streamer": {"name": "someone"},
    "comments": [
        {
            "content_offset_seconds": 12.5,
            "commenter": {"display_name": "Bob", "name": "bob", "_id": "42"},
            "message": {"body": "LUL that was close"},
        },
        {
            "content_offset_seconds": 3,
            "commenter": {"display_name": None, "name": "alice", "_id": "7"},
            "message": {"body": "hi"},
        },
    ],
}


def test_parses_twitch_downloader_format_sorted_by_time() -> None:
    assert parse_chat(TWITCH_DOWNLOADER) == [
        ChatMessage(3.0, "alice", "hi"),
        ChatMessage(12.5, "Bob", "LUL that was close"),
    ]


def test_parses_simple_list_format() -> None:
    data = [{"t": 2, "user": "u1", "text": "a"}, {"t": 1.5, "user": "u2", "text": "b"}]
    assert parse_chat(data) == [ChatMessage(1.5, "u2", "b"), ChatMessage(2.0, "u1", "a")]


def test_malformed_entries_are_skipped_not_fatal() -> None:
    data = {
        "comments": [
            {"content_offset_seconds": "soon", "commenter": {"name": "x"}, "message": {"body": "bad time"}},
            {"commenter": {"name": "x"}, "message": {"body": "no time"}},
            {"content_offset_seconds": 1.0, "commenter": {"name": "x"}},
            {"content_offset_seconds": -4.0, "commenter": {"name": "x"}, "message": {"body": "negative"}},
            "not even an object",
            {"content_offset_seconds": 2.0, "commenter": {"name": "ok"}, "message": {"body": "good"}},
            {"content_offset_seconds": True, "commenter": {"name": "x"}, "message": {"body": "bool time"}},
            {"content_offset_seconds": float("nan"), "commenter": {"name": "x"}, "message": {"body": "nan"}},
        ]
    }
    assert parse_chat(data) == [ChatMessage(2.0, "ok", "good")]


def test_missing_commenter_becomes_empty_user() -> None:
    data = {"comments": [{"content_offset_seconds": 1.0, "message": {"body": "anon"}}]}
    assert parse_chat(data) == [ChatMessage(1.0, "", "anon")]


@pytest.mark.parametrize("data", [{"no_comments": []}, "text", 5, None, {"comments": "nope"}])
def test_unrecognised_top_level_shape_is_an_error(data: object) -> None:
    with pytest.raises(ValueError, match="chat"):
        parse_chat(data)


def test_load_chat_reads_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([{"t": 1, "user": "ü", "text": "ça va"}]), encoding="utf-8")
    assert load_chat(path) == [ChatMessage(1.0, "ü", "ça va")]
