"""Ground-truth snapshots: everything Twitch said about a VOD's clips, saved to disk.

Clips lose their link to a VOD when Twitch deletes the VOD, so ground truth has a shelf
life. The eval never calls Twitch: it reads a snapshot, which makes a result reproducible
offline and lets a before/after comparison use identical ground truth.

A snapshot holds the raw API objects, unfiltered, so a later change to the filtering rules
can be re-applied to old snapshots. Files are never overwritten, because a newer snapshot
can hold less than an older one.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from vodcut.eval.helix import Progress, Video


class ClipSource(Protocol):
    """The part of HelixClient this module uses."""

    def get_video(self, video_id: str) -> Video: ...

    def get_clips(
        self, broadcaster_id: str, start: datetime, end: datetime, *, on_progress: Progress | None = None
    ) -> list[dict[str, Any]]: ...


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fetched_at: datetime
    video: Video
    clips: list[dict[str, Any]]  # raw Helix objects, for every VOD of the broadcaster


def take_snapshot(
    helix: ClipSource, video_id: str, now: datetime, on_progress: Progress | None = None
) -> Snapshot:
    """Fetch every clip its broadcaster's viewers created from the VOD's start until now.

    The API truncates both bounds to the minute, so the end is rounded up to the next one.
    """
    video = helix.get_video(video_id)
    start = video.created_at.replace(second=0, microsecond=0)
    end = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    clips = helix.get_clips(video.broadcaster_id, start, end, on_progress=on_progress)
    return Snapshot(fetched_at=now, video=video, clips=clips)


def write_snapshot(snapshot: Snapshot, helix_dir: Path) -> Path:
    folder = helix_dir / snapshot.video.id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{snapshot.fetched_at.astimezone(UTC):%Y%m%dT%H%M%SZ}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; snapshots are never overwritten")
    partial = path.with_suffix(".partial")
    partial.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    partial.replace(path)
    return path


def latest_snapshot_path(helix_dir: Path, video_id: str) -> Path:
    found = sorted((helix_dir / video_id).glob("*.json"))  # the timestamp names sort by time
    if not found:
        raise ValueError(f"no ground truth saved for VOD {video_id}; run: vodcut snapshot {video_id}")
    return found[-1]


def load_snapshot(path: Path) -> Snapshot:
    try:
        return Snapshot.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise ValueError(f"{path} is not a valid snapshot: {exc}") from exc
