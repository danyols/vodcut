"""Names to spell right in the captions, saved per streamer in ``<data>/names.json``.

Kept short on purpose. The speech model takes the names as a hint, and a long list makes it
hear names that nobody said (DECISIONS.md D31).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

MAX_NAMES = 30


def split_names(text: str) -> list[str]:
    return [name for name in (" ".join(part.split()) for part in text.split(",")) if name]


def merge_names(old: Iterable[str], new: Iterable[str]) -> list[str]:
    """Both lists without repeats. A new spelling replaces the old one, so "core" can become "CORE"."""
    merged = {name.casefold(): name for name in old}
    merged.update({name.casefold(): name for name in new})
    return list(merged.values())


def names_file(data_dir: Path) -> Path:
    return data_dir / "names.json"


def load_all(data_dir: Path) -> dict[str, list[str]]:
    path = names_file(data_dir)
    if not path.is_file():
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    valid = isinstance(saved, dict) and all(
        isinstance(names, list) and all(isinstance(name, str) for name in names) for names in saved.values()
    )
    if not valid:
        raise ValueError(f'{path} must look like {{"streamer": ["Name", "Name"]}}')
    everyone: dict[str, list[str]] = {}
    for streamer, names in saved.items():  # edited by hand, it may hold both "Jason" and "jason"
        everyone[streamer.casefold()] = merge_names(everyone.get(streamer.casefold(), []), names)
    return everyone


def saved_names(data_dir: Path, streamer: str | None) -> list[str]:
    return load_all(data_dir).get(streamer.casefold(), []) if streamer else []


def save_names(data_dir: Path, streamer: str, names: Sequence[str]) -> None:
    if len(names) > MAX_NAMES:
        raise ValueError(
            f"{len(names)} names is too many (at most {MAX_NAMES}): with a long list the captions "
            "start to contain names nobody said. Keep the ones this streamer really says"
        )
    everyone = load_all(data_dir)
    everyone[streamer.casefold()] = list(names)
    path = names_file(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
    partial.write_text(json.dumps(everyone, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)
