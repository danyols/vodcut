from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from vodcut.config import ScoringConfig, load_scoring_config

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(autouse=True)
def _require_ffmpeg() -> None:
    """Integration tests need the real tools. Missing tools are a failure, never a skip:
    a skipped test looks like a passing one, and these are the tests that prove the
    pipeline works end to end."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            pytest.fail(
                f"{tool} is not on PATH. Run `uv run vodcut doctor` for the install command, "
                "then open a new terminal. To run only the tests that need no tools: "
                "uv run pytest tests/unit"
            )


@pytest.fixture
def fixture_video() -> Path:
    path = FIXTURES / "fixture.mp4"
    assert path.is_file(), "tests/fixtures/fixture.mp4 is missing; run tests/fixtures/make_fixture.py"
    return path


@pytest.fixture
def fixture_chat() -> Path:
    return FIXTURES / "chat.json"


@pytest.fixture
def fixture_config() -> ScoringConfig:
    return load_scoring_config(FIXTURES / "fixture.toml")
