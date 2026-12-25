"""Chat log parsing.

Two input shapes are accepted:

  * TwitchDownloaderCLI JSON: ``{"comments": [{"content_offset_seconds": 12.5,
    "commenter": {"display_name": ...}, "message": {"body": ...}}, ...]}``
  * A simple list: ``[{"t": 12.5, "user": "bob", "text": "LUL"}, ...]`` (used by the
    synthetic fixture, and easy to produce from any other source).

Timestamps are already seconds from the start of the VOD, so there is no clock to sync:
the only alignment needed later is the reaction lag.

Real chat logs are messy, so a malformed entry is skipped rather than failing the whole
VOD. An unrecognised file shape is an error, because that means the wrong file.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("vodcut.chat")


@dataclass(frozen=True)
class ChatMessage:
    t_s: float  # seconds from the start of the VOD
    user: str
    text: str


def _time(value: Any) -> float | None:
    # bool is a subclass of int in Python; True must not be read as 1 second.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    seconds = float(value)
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _from_twitch_downloader(entry: Any) -> ChatMessage | None:
    if not isinstance(entry, dict):
        return None
    t_s = _time(entry.get("content_offset_seconds"))
    message = entry.get("message")
    body = message.get("body") if isinstance(message, dict) else None
    if t_s is None or not isinstance(body, str):
        return None
    commenter = entry.get("commenter")
    user = ""
    if isinstance(commenter, dict):
        user = next(
            (str(commenter[key]) for key in ("display_name", "name", "_id") if commenter.get(key)), ""
        )
    return ChatMessage(t_s, user, body)


def _from_simple(entry: Any) -> ChatMessage | None:
    if not isinstance(entry, dict):
        return None
    t_s = _time(entry.get("t"))
    text = entry.get("text")
    if t_s is None or not isinstance(text, str):
        return None
    return ChatMessage(t_s, str(entry.get("user") or ""), text)


def parse_chat(data: object) -> list[ChatMessage]:
    """Parse decoded JSON into messages sorted by time."""
    if isinstance(data, dict) and isinstance(data.get("comments"), list):
        parsed = [_from_twitch_downloader(entry) for entry in data["comments"]]
    elif isinstance(data, list):
        parsed = [_from_simple(entry) for entry in data]
    else:
        raise ValueError(
            "unrecognised chat file: expected TwitchDownloader JSON with a 'comments' list, "
            "or a list of {t, user, text} objects"
        )
    return sorted((message for message in parsed if message is not None), key=lambda m: m.t_s)


def load_chat(path: Path) -> list[ChatMessage]:
    # utf-8-sig also accepts a leading byte-order mark, which Windows tools often write
    # and which plain utf-8 + json rejects.
    with path.open(encoding="utf-8-sig") as handle:
        return parse_chat(json.load(handle))


def load_streamer(path: Path) -> str | None:
    """The streamer's login name, if there is a chat log and it says so."""
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8-sig") as handle:
            root = json.load(handle)
    except ValueError as exc:  # only needed for the names, so not worth failing for
        logger.warning("cannot tell whose VOD this is, so no saved names are used: %s: %s", path, exc)
        return None
    streamer = root.get("streamer") if isinstance(root, dict) else None
    if not isinstance(streamer, dict):
        return None
    name = streamer.get("login") or streamer.get("name")
    return name if isinstance(name, str) else None
