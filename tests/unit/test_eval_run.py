"""Gathering a VOD's inputs for an eval run, and the provenance each run carries."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vodcut.config import ScoringConfig
from vodcut.eval.helix import Video
from vodcut.eval.report import (
    BEGIN_MARKER,
    END_MARKER,
    NO_RUNS,
    append_to_eval_md,
    check_eval_md,
    git_state,
    render_run,
    run_record,
    write_run,
)
from vodcut.eval.run import InputRecord, check_duration, check_heights, check_request, prepare_vod
from vodcut.eval.snapshot import Snapshot, write_snapshot

NOW = datetime(2026, 11, 3, tzinfo=UTC)


def clip(**changes: Any) -> dict[str, Any]:
    return {"id": "a", "video_id": "111", "vod_offset": 60, "duration": 30.0, "view_count": 2, **changes}


def make_vod(data: Path, clips: list[dict[str, Any]], chat: bool = True) -> None:
    folder = data / "vods" / "111"
    folder.mkdir(parents=True)
    (folder / "video.mp4").write_bytes(b"x")
    if chat:
        (folder / "chat.json").write_text("[]", encoding="utf-8")
    write_snapshot(
        Snapshot(fetched_at=NOW, video=Video("111", "777", NOW, 3600), clips=clips), data / "helix"
    )


def test_prepare_filters_the_snapshot_and_fingerprints_it(tmp_path: Path) -> None:
    make_vod(tmp_path, [clip(), clip(id="b", vod_offset=None)])
    inputs = prepare_vod(tmp_path, "111", use_chat=True)
    assert [c.id for c in inputs.clips] == ["a"]
    assert inputs.dropped["no_offset"] == 1
    assert inputs.snapshot_name == "20261103T000000Z.json"
    assert len(inputs.snapshot_sha256) == 12


def test_missing_chat_is_an_error_unless_asked_for(tmp_path: Path) -> None:
    """Quietly scoring without chat would record a result for a different method."""
    make_vod(tmp_path, [clip()], chat=False)
    with pytest.raises(ValueError, match="--no-chat"):
        prepare_vod(tmp_path, "111", use_chat=True)
    assert prepare_vod(tmp_path, "111", use_chat=False).chat is None


def test_missing_video_and_unusable_ground_truth_fail_before_any_decoding(tmp_path: Path) -> None:
    make_vod(tmp_path, [clip(video_id="other")])
    with pytest.raises(ValueError, match="no usable clips"):
        prepare_vod(tmp_path, "111", use_chat=True)
    (tmp_path / "vods" / "111" / "video.mp4").unlink()
    with pytest.raises(ValueError, match="vodcut download 111"):
        prepare_vod(tmp_path, "111", use_chat=True)


def test_a_file_that_is_not_the_whole_vod_is_refused() -> None:
    check_duration("111", file_s=3570.0, twitch_s=3600.0)  # container rounding, trailing segment
    with pytest.raises(ValueError, match="111"):
        check_duration("111", file_s=1800.0, twitch_s=3600.0)  # truncated download
    with pytest.raises(ValueError, match="snapshot"):
        check_duration("111", file_s=7200.0, twitch_s=3600.0)  # snapshot taken mid-stream


# --- report ---------------------------------------------------------------------------


def test_record_and_report_carry_split_snapshot_and_missing_signals() -> None:
    entry = InputRecord("111", "20261103T000000Z.json", "abcdef123456", 480, 10, None, ["chat_rate"])
    record = run_record([], ScoringConfig(), "abc", False, "t", "x", split="test", inputs=[entry])
    assert record["split"] == "test"
    assert record["inputs"][0]["snapshot"] == "20261103T000000Z.json"
    text = render_run(record)
    assert "test VODs" in text
    assert "abcdef123456" in text
    assert "chat_rate" in text


def test_first_run_replaces_the_placeholder(tmp_path: Path) -> None:
    path = tmp_path / "EVAL.md"
    path.write_text(f"{NO_RUNS}\n{BEGIN_MARKER}\n\n{NO_RUNS}\n\n{END_MARKER}\n", encoding="utf-8")
    append_to_eval_md(path, "RUN")
    before, block = path.read_text(encoding="utf-8").split(BEGIN_MARKER)
    assert NO_RUNS in before  # only the generated block is ever touched
    assert NO_RUNS not in block


def test_eval_md_is_checked_without_changing_it(tmp_path: Path) -> None:
    path = tmp_path / "EVAL.md"
    with pytest.raises(ValueError, match=r"EVAL\.md"):
        check_eval_md(path)
    for text in ("no markers", f"{END_MARKER}\n{BEGIN_MARKER}"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="marker"):
            check_eval_md(path)


def test_appending_results_does_not_make_the_next_run_look_dirty(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    package = tmp_path / "src"
    package.mkdir()
    for file in (tmp_path / "EVAL.md", tmp_path / "pyproject.toml", package / "a.py"):
        file.write_text("1", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "x")
    (tmp_path / "EVAL.md").write_text("2", encoding="utf-8")
    assert git_state(package)[1] is False
    (tmp_path / "notes.txt").write_text("untracked, but not code", encoding="utf-8")
    assert git_state(package)[1] is False
    (package / "new.py").write_text("1", encoding="utf-8")  # imported but not in the commit
    assert git_state(package)[1] is True
    (package / "new.py").unlink()
    (tmp_path / "pyproject.toml").write_text("2", encoding="utf-8")  # outside cwd, still counts
    assert git_state(package)[1] is True


def test_a_run_record_is_never_overwritten(tmp_path: Path) -> None:
    record = run_record([], ScoringConfig(), "abc", False, "2026-01-01T00:00:00Z", "x")
    write_run(record, tmp_path)
    with pytest.raises(FileExistsError):
        write_run(record, tmp_path)


def test_check_request_refuses_what_would_fail_after_decoding() -> None:
    check_request("111", 3600.0, ScoringConfig())
    with pytest.raises(ValueError, match="do not fit"):
        check_request("111", 3600.0, ScoringConfig(clips_per_hour=121))


def test_mixed_resolutions_are_refused() -> None:
    check_heights({"111": 480, "222": 480})
    with pytest.raises(ValueError, match="720"):
        check_heights({"111": 480, "222": 720})
