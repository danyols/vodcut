from __future__ import annotations

from pathlib import Path

import pytest
from dotenv import find_dotenv

from vodcut import cli

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _own_settings_do_not_reach_the_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's .env may say where their data is. Tests must not read or write there."""

    def find(usecwd: bool = False) -> str:
        found = find_dotenv(usecwd=usecwd)
        return "" if found and Path(found).resolve().parent == REPO else found

    monkeypatch.setattr(cli, "find_dotenv", find)
    monkeypatch.delenv("VODCUT_DATA_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", "set-so-that-no-command-changes-it")
