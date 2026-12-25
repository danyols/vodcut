from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.ingest.chat import load_streamer
from vodcut.names import MAX_NAMES, merge_names, names_file, save_names, saved_names, split_names


def test_split_names() -> None:
    assert split_names(" Lacy, Will  Neff ,, CORE,") == ["Lacy", "Will Neff", "CORE"]


def test_a_new_spelling_replaces_the_old_one() -> None:
    assert merge_names(["core", "Lacy"], ["CORE", "Chibu"]) == ["CORE", "Lacy", "Chibu"]


def test_names_are_kept_per_streamer(tmp_path: Path) -> None:
    assert saved_names(tmp_path, "jasontheween") == []
    save_names(tmp_path, "JasonTheWeen", ["Lacy"])
    save_names(tmp_path, "other", ["Zoë"])
    assert saved_names(tmp_path, "jasontheween") == ["Lacy"]
    assert saved_names(tmp_path, "OTHER") == ["Zoë"]
    assert saved_names(tmp_path, None) == []
    assert [p.name for p in tmp_path.iterdir()] == ["names.json"]


def test_too_many_names_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="too many"):
        save_names(tmp_path, "x", [f"n{i}" for i in range(MAX_NAMES + 1)])
    assert not names_file(tmp_path).exists()


@pytest.mark.parametrize("text", ["{oops", "[]", '{"x": "Lacy"}', '{"x": [1]}'])
def test_a_broken_file_is_an_error_and_is_not_overwritten(tmp_path: Path, text: str) -> None:
    names_file(tmp_path).write_text(text)
    with pytest.raises(ValueError, match=r"names\.json"):
        save_names(tmp_path, "x", ["Lacy"])
    assert names_file(tmp_path).read_text() == text


def test_the_command_adds_removes_and_shows(tmp_path: Path) -> None:
    def names(*args: str) -> str:
        result = CliRunner().invoke(cli.app, ["names", *args, "--data-dir", str(tmp_path)])
        assert result.exit_code == 0, result.output
        return result.output

    names("jasontheween", "Lacy, Chibu, core")
    assert "Lacy, Chibu, CORE" in names("jasontheween", "CORE")
    assert "Lacy, CORE" in names("jasontheween", "chibu", "--remove")
    assert "jasontheween: Lacy, CORE" in names()
    assert saved_names(tmp_path, "jasontheween") == ["Lacy", "CORE"]


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        ({"streamer": {"name": "Jason", "login": "jasontheween"}, "comments": []}, "jasontheween"),
        ({"streamer": {"name": "Jason"}, "comments": []}, "Jason"),
        ({"comments": []}, None),
        ([], None),
    ],
)
def test_the_streamer_comes_from_the_chat_log(tmp_path: Path, root: object, expected: str | None) -> None:
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(root))
    assert load_streamer(path) == expected


def test_no_chat_log_means_no_streamer(tmp_path: Path) -> None:
    assert load_streamer(tmp_path / "missing.json") is None


def test_a_broken_chat_log_means_no_streamer(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    path.write_text('{"streamer": {"login"')
    assert load_streamer(path) is None


def test_two_spellings_of_a_streamer_are_merged_not_lost(tmp_path: Path) -> None:
    names_file(tmp_path).write_text('{"Jason": ["Lacy"], "jason": ["CORE"]}')
    save_names(tmp_path, "other", ["x"])
    assert saved_names(tmp_path, "jason") == ["Lacy", "CORE"]
