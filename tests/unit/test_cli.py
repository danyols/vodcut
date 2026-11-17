from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from vodcut import __version__, cli, doctor
from vodcut.doctor import CheckResult, Status

runner = CliRunner()


def patch_run_all(monkeypatch: pytest.MonkeyPatch, results: list[CheckResult]) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_run_all(redis_url: str, deep: bool = False) -> list[CheckResult]:
        seen["redis_url"] = redis_url
        seen["deep"] = deep
        return results

    monkeypatch.setattr(doctor, "run_all", fake_run_all)
    return seen


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test in an empty directory with no REDIS_URL, so no real .env leaks in."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REDIS_URL", raising=False)


def test_version_prints_version() -> None:
    result = runner.invoke(cli.app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_doctor_exits_1_when_a_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_run_all(monkeypatch, [CheckResult("ffmpeg", Status.FAIL, "not found on PATH", fix="install it")])
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 1
    assert "[FAIL] ffmpeg" in result.output


def test_doctor_exits_0_with_only_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_run_all(monkeypatch, [CheckResult("nvenc", Status.WARN, "fallback", fix="update driver")])
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0


def test_doctor_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_run_all(monkeypatch, [])
    runner.invoke(cli.app, ["doctor"])
    assert seen == {"redis_url": cli.DEFAULT_REDIS_URL, "deep": False}


def test_doctor_passes_flags_through(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_run_all(monkeypatch, [])
    runner.invoke(cli.app, ["doctor", "--deep", "--redis-url", "redis://other:7000/1"])
    assert seen == {"redis_url": "redis://other:7000/1", "deep": True}


def test_doctor_reads_redis_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_run_all(monkeypatch, [])
    monkeypatch.setenv("REDIS_URL", "redis://from-env:6379/0")
    runner.invoke(cli.app, ["doctor"])
    assert seen["redis_url"] == "redis://from-env:6379/0"


def test_doctor_reads_redis_url_from_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_run_all(monkeypatch, [])
    (tmp_path / ".env").write_text("REDIS_URL=redis://from-dotenv:6379/0\n")
    runner.invoke(cli.app, ["doctor"])
    monkeypatch.delenv("REDIS_URL", raising=False)  # load_dotenv wrote it; do not leak to other tests
    assert seen["redis_url"] == "redis://from-dotenv:6379/0"


def test_help_never_prints_the_redis_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """REDIS_URL can carry a password; it must not be echoed as a default in --help."""
    monkeypatch.setenv("REDIS_URL", "redis://:s3cret@localhost:6379/0")
    result = runner.invoke(cli.app, ["doctor", "--help"])
    assert result.exit_code == 0
    assert "s3cret" not in result.output
