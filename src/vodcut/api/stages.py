"""The work of a job, one function per lane.

Both are safe to repeat. A finished download, window list or clip is only ever visible under
its final name once it is complete, and is not made again. So a job that is tried again
carries on where it stopped.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from vodcut.api.jobs import Clip, Job, Lane
from vodcut.config import RenderConfig, ScoringConfig
from vodcut.ingest import media
from vodcut.ingest.chat import load_chat, load_streamer
from vodcut.ingest.download import (
    DownloadError,
    Runner,
    ToolMissingError,
    VodBusyError,
    VodPaths,
    download_chat,
    download_video,
    run_visible,
    run_with_percent,
    stream_url,
    vod_lock,
    vod_paths,
)
from vodcut.names import merge_names, saved_names, split_names
from vodcut.render.asr import Transcriber, load_transcriber
from vodcut.render.render import add_names, choose_encoder, clip_name, render_clip
from vodcut.render.select import choose_windows
from vodcut.timing import StageTiming, stage

logger = logging.getLogger("vodcut.stages")

BUSY_WAIT_S = 5.0


def job_folder(data_dir: Path, job_id: str) -> Path:
    return data_dir / "jobs" / job_id


def clips_folder(data_dir: Path, job_id: str) -> Path:
    return job_folder(data_dir, job_id) / "clips"


def write_once(target: Path, text: str) -> None:
    """Write a file so that it is only ever seen complete, also if two processes do it at once."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}")
    partial.write_text(text, encoding="utf-8")
    try:
        partial.rename(target) if sys.platform == "win32" else os.link(partial, target)
    except FileExistsError:
        pass  # the other one was first, with the same content
    finally:
        partial.unlink(missing_ok=True)


@contextmanager
def wait_for_vod(folder: Path, sleep: Callable[[float], None] = time.sleep) -> Iterator[None]:
    """Hold a VOD's folder, waiting while another job downloads the same VOD."""
    while True:
        lock = vod_lock(folder)
        try:
            lock.__enter__()
        except VodBusyError:
            logger.info("waiting for another download of the same VOD")
            sleep(BUSY_WAIT_S)
            continue
        break
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


@dataclass
class Stages:
    """One per worker process: it keeps the speech model loaded between jobs."""

    data_dir: Path
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    max_height: int | None = None
    # Told what is happening, if set; may raise to stop. Without it, tools show their own progress.
    progress: Callable[[str], None] | None = None
    _encoder: str | None = None
    _transcriber: Transcriber | None = None
    _loaded_on: str | None = None

    def run(self, job: Job, timings: list[StageTiming]) -> list[Clip]:
        """Do the job's current lane. The CPU lane has no clips to show yet."""
        if job.lane is Lane.CPU:
            self.select(job, timings)
            return []
        return self.make_clips(job, timings)

    def run_all(self, job: Job, timings: list[StageTiming], progress: Callable[[str], None]) -> list[Clip]:
        """Both lanes, one after the other, for the simple mode."""
        self.progress = progress
        self.select(job, timings)
        return self.make_clips(job, timings)

    def _say(self, step: str) -> None:
        if self.progress is not None:
            self.progress(step)

    def _downloading(self, what: str) -> Runner:
        self._say(f"Downloading the {what}")
        if self.progress is None:
            return run_visible
        return run_with_percent(lambda percent: self._say(f"Downloading the {what}, {percent}%"))

    def _windows_file(self, job: Job) -> Path:
        return job_folder(self.data_dir, job.id) / "windows.json"

    def select(self, job: Job, timings: list[StageTiming]) -> None:
        """Download the VOD, score it, and write down which stretches to render."""
        target = self._windows_file(job)
        if target.exists():
            return
        paths = vod_paths(self.data_dir, job.request.vod)
        try:
            self._download(job, paths, timings)
        except ToolMissingError:
            raise
        except DownloadError as exc:
            raise DownloadError(
                f"could not download VOD {job.request.vod}. Check the link: the VOD may be deleted or for "
                f"subscribers only. The terminal shows the details ({exc})"
            ) from exc
        self._say("Finding the best moments")
        windows, skipped = choose_windows(
            paths.video,
            load_chat(paths.chat),
            self.scoring,
            self.render,
            job.request.top_k,
            timings,
            job.id,
        )
        if not windows:
            dark = f" ({len(skipped)} skipped because the picture is dark)" if skipped else ""
            raise ValueError(f"found nothing worth clipping{dark}")
        text = json.dumps({
            "windows": [[w.start_s, w.end_s] for w in windows],
            "skipped_dark": [[w.start_s, w.end_s] for w in skipped],
        })  # fmt: skip
        write_once(target, text)

    def _download(self, job: Job, paths: VodPaths, timings: list[StageTiming]) -> None:
        with wait_for_vod(paths.video.parent):
            with stage("download_chat", sink=timings, job_id=job.id):
                download_chat(job.request.vod, paths.chat, self._downloading("chat"))
            with stage("download_video", sink=timings, job_id=job.id):
                run = self._downloading("video")
                download_video(job.request.vod, paths.video, self.max_height, run)

    def make_clips(self, job: Job, timings: list[StageTiming]) -> list[Clip]:
        request = job.request
        spans = json.loads(self._windows_file(job).read_text(encoding="utf-8"))["windows"]
        folder = clips_folder(self.data_dir, job.id)
        clips = [
            Clip(rank=rank, start_s=start_s, end_s=end_s, file=clip_name(rank, start_s))
            for rank, (start_s, end_s) in enumerate(spans, start=1)
        ]
        missing = [clip for clip in clips if not (folder / clip.file).exists()]
        if not missing:
            return clips

        for leftover in folder.glob(".render-*"):  # from a worker that was killed
            shutil.rmtree(leftover, ignore_errors=True)

        paths = vod_paths(self.data_dir, request.vod)
        video = paths.video
        cfg = self.render
        if request.facecam is not None:
            cfg = cfg.model_copy(update={"facecam": request.facecam})
        if request.caption_style is not None:
            cfg = cfg.model_copy(update={"caption_style": request.caption_style})
        url = None
        if request.hq:
            with stage("stream_url", sink=timings, job_id=job.id):
                url = stream_url(request.vod)
        if self._encoder is None:
            self._encoder = choose_encoder(cfg.encoder)
        transcribe = None
        if request.captions and media.probe(video).has_audio:
            saved = saved_names(self.data_dir, load_streamer(paths.chat))
            names = merge_names(saved, split_names(request.names))
            transcribe = self._speech(add_names(cfg.hotwords, ", ".join(names)), job, timings)
        for clip in missing:
            self._say(f"Making clip {clip.rank} of {len(clips)}")
            target = folder / clip.file
            render_clip(
                video, clip.start_s, clip.end_s, target, cfg, self._encoder, transcribe, timings, url, job.id
            )
        return clips

    def _speech(self, hotwords: str, job: Job, timings: list[StageTiming]) -> Transcriber:
        # A different device than it was loaded on: the GPU failed during an earlier job. Try it again.
        if self._transcriber is None or self._transcriber.device != self._loaded_on:
            self._say("Loading the speech model")
            with stage("load_asr", sink=timings, job_id=job.id):
                self._transcriber = load_transcriber(
                    self.render.whisper_model, self.render.language, hotwords
                )
            self._loaded_on = self._transcriber.device
        self._transcriber.expect(hotwords)
        return self._transcriber
