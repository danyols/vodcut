from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from vodcut import __version__, cli, doctor
from vodcut.doctor import CheckResult, Status
from vodcut.eval.helix import Progress, Video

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


# --- download, snapshot, eval -----------------------------------------------------------


def test_download_rejects_a_bad_id_with_one_line() -> None:
    result = runner.invoke(cli.app, ["download", "../../etc"])
    assert result.exit_code == 1
    assert "not a Twitch VOD" in result.output


def test_download_fetches_chat_before_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing chat tool must show up before a multi-GB video download, not after."""
    calls: list[str] = []

    def fake_chat(video_id: str, target: Path) -> bool:
        calls.append(f"chat {video_id}")
        return True

    def fake_video(video_id: str, target: Path, max_height: int | None) -> bool:
        calls.append(f"video {video_id} {max_height}")
        return True

    monkeypatch.setattr(cli, "download_chat", fake_chat)
    monkeypatch.setattr(cli, "download_video", fake_video)
    result = runner.invoke(cli.app, ["download", "https://www.twitch.tv/videos/5", "--max-height", "480"])
    assert result.exit_code == 0, result.output
    assert calls == ["chat 5", "video 5 480"]


def test_snapshot_without_credentials_names_the_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWITCH_CLIENT_ID", raising=False)
    monkeypatch.delenv("TWITCH_CLIENT_SECRET", raising=False)
    result = runner.invoke(cli.app, ["snapshot", "111"])
    assert result.exit_code == 1
    assert "TWITCH_CLIENT_ID" in result.output


def test_snapshot_saves_the_file_and_reports_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeHelix:
        def get_video(self, video_id: str) -> Video:
            return Video(video_id, "7", datetime(2026, 11, 1, tzinfo=UTC), 3600)

        def get_clips(
            self, broadcaster_id: str, start: datetime, end: datetime, *, on_progress: Progress | None = None
        ) -> list[dict[str, Any]]:
            return [{"id": "a", "video_id": "111", "vod_offset": 5, "duration": 30.0}]

    monkeypatch.setattr(cli, "_helix_from_env", FakeHelix)
    result = runner.invoke(cli.app, ["snapshot", "111"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert (summary["usable_clips"], summary["moments"], summary["eligible"]) == (1, 1, False)
    assert Path(summary["snapshot"]).is_file()


def test_snapshot_warns_about_an_old_vod_before_the_long_sweep(capsys: pytest.CaptureFixture[str]) -> None:
    progress = cli.snapshot_progress("111", interactive=False)
    progress(0, cli.OLD_VOD_DAYS + 1, 0)
    warning = capsys.readouterr().err
    assert "VOD 111 is 61 days old" in warning
    assert "Ctrl+C" in warning
    progress(1, cli.OLD_VOD_DAYS + 1, 5)
    assert capsys.readouterr().err == ""  # no progress line when output goes to a file


def test_snapshot_shows_progress_on_one_line_in_a_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    progress = cli.snapshot_progress("111", interactive=True)
    progress(0, 2, 0)
    progress(1, 2, 40)
    progress(2, 2, 90)
    shown = capsys.readouterr()
    assert shown.out == ""  # stdout carries only the JSON
    assert "old" not in shown.err
    assert "day 1 of 2, 40 clips" in shown.err
    assert shown.err.count("\n") == 1
    assert shown.err.endswith("\n")


def test_eval_requires_a_split_and_checks_inputs_first() -> None:
    assert runner.invoke(cli.app, ["eval", "111", "--label", "x"]).exit_code == 2
    result = runner.invoke(cli.app, ["eval", "111", "--label", "x", "--split", "dev"])
    assert result.exit_code == 1
    assert "EVAL.md" in result.output
