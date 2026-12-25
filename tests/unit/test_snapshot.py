"""Ground-truth snapshots: what is saved from Twitch, and how it is found again."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vodcut.eval.helix import Progress, Video
from vodcut.eval.snapshot import (
    Snapshot,
    latest_snapshot_path,
    load_snapshot,
    take_snapshot,
    write_snapshot,
)

CREATED = datetime(2026, 11, 1, 12, 0, 40, tzinfo=UTC)
NOW = datetime(2026, 11, 3, 9, 30, 5, tzinfo=UTC)
RAW: list[dict[str, Any]] = [
    {"id": "a", "video_id": "111", "vod_offset": 60, "duration": 30.0, "title": "caf\u00e9"},
    {"id": "b", "video_id": "", "vod_offset": None, "duration": 12.5},
]


class FakeHelix:
    def __init__(self) -> None:
        self.window: tuple[str, datetime, datetime] | None = None

    def get_video(self, video_id: str) -> Video:
        return Video(video_id, "777", CREATED, 3600)

    def get_clips(
        self, broadcaster_id: str, start: datetime, end: datetime, *, on_progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        self.window = (broadcaster_id, start, end)
        return RAW


def snapshot(fetched_at: datetime = NOW) -> Snapshot:
    return take_snapshot(FakeHelix(), "111", fetched_at)


def test_sweep_runs_from_vod_start_to_now_in_whole_minutes() -> None:
    """Twitch truncates both bounds to the minute, so round outwards or lose the last clips."""
    helix = FakeHelix()
    take_snapshot(helix, "111", NOW)
    assert helix.window == (
        "777",
        datetime(2026, 11, 1, 12, 0, tzinfo=UTC),
        datetime(2026, 11, 3, 9, 31, tzinfo=UTC),
    )


def test_round_trip_keeps_the_raw_clips_untouched(tmp_path: Path) -> None:
    path = write_snapshot(snapshot(), tmp_path)
    assert path == tmp_path / "111" / "20261103T093005Z.json"
    loaded = load_snapshot(path)
    assert loaded == snapshot()
    assert loaded.clips == RAW  # including the unusable one: filtering happens at eval time


def test_a_new_snapshot_never_replaces_an_old_one(tmp_path: Path) -> None:
    """Clips vanish when the VOD does, so a later snapshot can be worse than an earlier one."""
    first = write_snapshot(snapshot(), tmp_path)
    second = write_snapshot(snapshot(NOW + timedelta(hours=1)), tmp_path)
    assert first.exists()
    assert latest_snapshot_path(tmp_path, "111") == second
    with pytest.raises(FileExistsError):
        write_snapshot(snapshot(), tmp_path)


def test_missing_snapshot_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vodcut snapshot 111"):
        latest_snapshot_path(tmp_path, "111")


def test_a_damaged_snapshot_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text('{"video": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"x\.json"):
        load_snapshot(path)
