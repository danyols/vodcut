"""What a job is: the request, its state, and its results. No I/O."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vodcut.config import CaptionStyle, RenderConfig
from vodcut.ingest.download import parse_video_id


class Lane(StrEnum):
    """A job goes through both, in this order. Each has its own queue and workers."""

    CPU = "cpu"  # download, score, pick the clips
    GPU = "gpu"  # captions and encoding


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class JobRequest(BaseModel):
    """Takes a VOD, never a file path: a web request must not choose files on this PC."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    vod: str = Field(description="Twitch VOD ID or link.")
    top_k: int | None = Field(None, ge=1, le=100, description="How many clips. Default: by VOD length.")
    hq: bool = Field(False, description="Take the picture from Twitch in full quality.")
    captions: bool = True
    caption_style: CaptionStyle | None = Field(None, description="Default: as configured.")
    names: str = Field("", max_length=500, description="Names to spell right in the captions.")
    facecam: tuple[float, float, float, float] | None = None

    @field_validator("vod")
    @classmethod
    def _vod_id(cls, value: str) -> str:
        return parse_video_id(value)

    @field_validator("facecam")
    @classmethod
    def _box(cls, value: tuple[float, float, float, float] | None) -> Any:
        return RenderConfig(facecam=value).facecam


class Clip(BaseModel):
    rank: int
    start_s: float
    end_s: float
    file: str  # name inside the job's clips folder


class Job(BaseModel):
    id: str
    request: JobRequest
    state: JobState = JobState.QUEUED
    lane: Lane = Lane.CPU
    attempts: int = 0  # in the current lane
    error: str | None = None  # of the last failed attempt
    step: str | None = None  # what is happening now, in words; only in the simple mode (local.py)
    created_at: float
    updated_at: float
    clips: list[Clip] = []
    timings: list[dict[str, Any]] = []
