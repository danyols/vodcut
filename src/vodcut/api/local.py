"""The simple mode: a web page and one background thread, with no Redis and no other processes.

``vodcut serve`` and ``vodcut worker`` are for several workers that must survive each other. For one
person on one PC a list in memory is enough. Each job is also saved as a file, so closing the
program loses nothing: an unfinished job goes on at the next start, from its last finished stage.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import FrameType

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from vodcut.api.app import create_app
from vodcut.api.jobs import Clip, Job, JobRequest, JobState
from vodcut.api.stages import job_folder
from vodcut.ingest.media import hide_urls
from vodcut.timing import StageTiming

logger = logging.getLogger("vodcut.local")

PAGE = Path(__file__).with_name("page.html")
STOP_WAIT_S = 2.0
MAX_CRASHES = 3
SAVE_TRIES = 5

# Does a whole job. Calls the last argument with a short text whenever there is progress.
LocalWork = Callable[[Job, list[StageTiming], Callable[[str], None]], list[Clip]]


class CancelledError(Exception):
    """The user cancelled the job, or the program is closing."""


class LocalJobs:
    """Jobs of this one process, done one at a time in the order they came."""

    def __init__(self, data_dir: Path, work: LocalWork, clock: Callable[[], float] = time.time) -> None:
        self._data_dir = data_dir
        self._work = work
        self._clock = clock
        self._jobs: dict[str, Job] = {}
        self._cancelled: set[str] = set()
        self._changed = threading.Condition()  # guards everything above
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._load()

    # --- used by the web page ---

    def submit(self, request: JobRequest) -> Job:
        now = self._clock()
        job = Job(id=uuid.uuid4().hex, request=request, created_at=now, updated_at=now)
        with self._changed:
            self._save(job)
            self._jobs[job.id] = job
            self._changed.notify_all()
            return job.model_copy(deep=True)

    def get(self, job_id: str) -> Job | None:
        with self._changed:
            job = self._jobs.get(job_id)
            return None if job is None else job.model_copy(deep=True)

    def recent(self, limit: int = 50) -> list[Job]:
        """The newest first. A job that is not finished is always included."""
        with self._changed:
            newest = sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
            return [
                job.model_copy(deep=True)
                for index, job in enumerate(newest)
                if index < limit or job.state in (JobState.QUEUED, JobState.RUNNING)
            ]

    def cancel(self, job_id: str) -> bool:
        """A running job stops at its next sign of progress."""
        with self._changed:
            job = self._jobs.get(job_id)
            if job is None or job.state not in (JobState.QUEUED, JobState.RUNNING):
                return False
            if job.state is JobState.RUNNING:
                self._cancelled.add(job_id)
                job.step = "Stopping"
                # Already on disk, in case the program is closed before the job notices.
                self._save(job.model_copy(update={"state": JobState.FAILED, "error": "cancelled"}))
            else:
                self._update(job, JobState.FAILED, error="cancelled")
            return True

    def retry(self, job_id: str) -> bool:
        with self._changed:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.FAILED:
                return False
            job.attempts = 0
            self._update(job, JobState.QUEUED)
            self._changed.notify_all()
            return True

    # --- the background thread ---

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="jobs", daemon=True)
        self._thread.start()

    def closing(self) -> None:
        """The program is about to end. Safe to call from a signal handler: it takes no lock."""
        self._stopping.set()

    def stop(self) -> None:
        self.closing()
        with self._changed:
            self._changed.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=STOP_WAIT_S)
        with self._changed:
            for job in self._jobs.values():
                if job.state is JobState.RUNNING and job.id not in self._cancelled:
                    # Closed on purpose, so it goes on at the next start and is not counted as a crash.
                    waiting = {"state": JobState.QUEUED, "attempts": job.attempts - 1, "step": None}
                    self._save(job.model_copy(update=waiting))

    def _run(self) -> None:
        while True:
            with self._changed:
                while (job := self._next()) is None and not self._stopping.is_set():
                    self._changed.wait()
                if job is None or self._stopping.is_set():
                    return
                job.attempts += 1
                self._update(job, JobState.RUNNING)
                work_on = job.model_copy(deep=True)
            self._do(job, work_on)

    def _next(self) -> Job | None:
        waiting = [job for job in self._jobs.values() if job.state is JobState.QUEUED]
        return min(waiting, key=lambda job: job.created_at, default=None)

    def _do(self, job: Job, work_on: Job) -> None:
        timings: list[StageTiming] = []

        def progress(step: str) -> None:
            with self._changed:
                if self._stopping.is_set() or job.id in self._cancelled:
                    raise CancelledError
                job.step = step

        clips: list[Clip] = []
        error: str | None = None
        try:
            clips = self._work(work_on, timings, progress)
            progress("Finishing")  # a last chance to notice that it was cancelled
        except CancelledError:
            error = "cancelled"
        except Exception as exc:  # whatever it is, the page must go on working
            error = hide_urls(str(exc)) or type(exc).__name__
            # Ctrl+C also ends ffmpeg and yt-dlp, which looks like a failure a moment before we
            # hear that the program is closing.
            if not self._stopping.wait(STOP_WAIT_S / 2):
                logger.warning("job %s failed: %s: %s", job.id, type(exc).__name__, error)
        with self._changed:
            if error is not None and self._stopping.is_set():
                return  # not a failure: stop() saves it as waiting, unless it was cancelled
            self._cancelled.discard(job.id)
            job.timings += [{"stage": t.name, "seconds": round(t.seconds, 4), "ok": t.ok} for t in timings]
            job.clips = clips
            self._update(job, JobState.DONE if error is None else JobState.FAILED, error)

    # --- files ---

    def _file(self, job_id: str) -> Path:
        return job_folder(self._data_dir, job_id) / "job.json"

    def _update(self, job: Job, state: JobState, error: str | None = None) -> None:
        job.state, job.error, job.step, job.updated_at = state, error, None, self._clock()
        try:
            self._save(job)
        except OSError as exc:  # a full disk must not end the thread that does all the jobs
            logger.warning("job %s: could not save its state: %s", job.id, exc)

    def _save(self, job: Job) -> None:
        target = self._file(job.id)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name("job.partial")
        partial.write_text(job.model_dump_json(), encoding="utf-8")
        for tries_left in reversed(range(SAVE_TRIES)):
            try:
                partial.replace(target)
                return
            except PermissionError:  # on Windows: a virus scanner has the file open for a moment
                if not tries_left:
                    raise
                time.sleep(0.05)

    def _load(self) -> None:
        for path in (self._data_dir / "jobs").glob("*/job.json"):
            try:
                job = Job.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                logger.warning("ignoring %s: %s", path, exc)
                continue
            if job.state is JobState.RUNNING:  # the program did not close normally
                crashed = job.attempts >= MAX_CRASHES
                job.state = JobState.FAILED if crashed else JobState.QUEUED
                job.error = f"the program crashed {job.attempts} times during this job" if crashed else None
            job.step = None
            self._jobs[job.id] = job


def create_local_app(jobs: LocalJobs, data_dir: Path) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        jobs.start()
        yield
        jobs.stop()

    app = create_app(jobs, data_dir, lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page() -> HTMLResponse:
        # Not inside another site's page, where a click could be tricked out of the user.
        headers = {"Content-Security-Policy": "frame-ancestors 'none'"}
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers=headers)

    @app.get("/jobs")
    def recent() -> list[Job]:
        """The newest jobs first."""
        return jobs.recent()

    @app.post("/jobs/{job_id}/cancel", status_code=204)
    def cancel(job_id: str) -> None:
        if not jobs.cancel(job_id):
            raise HTTPException(409, "only a waiting or running job can be cancelled")

    @app.post("/jobs/{job_id}/retry", status_code=204)
    def retry(job_id: str) -> None:
        if not jobs.retry(job_id):
            raise HTTPException(409, "only a failed job can be tried again")

    return app


class _Server(uvicorn.Server):
    """Tells the jobs at once when Ctrl+C is pressed.

    uvicorn first waits for open responses, such as a clip that is playing. By then ffmpeg or
    yt-dlp, which get Ctrl+C too, would have ended and looked like a failed job.
    """

    def __init__(self, config: uvicorn.Config, jobs: LocalJobs) -> None:
        super().__init__(config)
        self._jobs = jobs

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self._jobs.closing()
        super().handle_exit(sig, frame)


def make_server(jobs: LocalJobs, data_dir: Path, port: int) -> uvicorn.Server:
    config = uvicorn.Config(
        create_local_app(jobs, data_dir),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=3,
    )
    return _Server(config, jobs)


def run_local(jobs: LocalJobs, data_dir: Path, port: int) -> None:
    with suppress(KeyboardInterrupt):  # uvicorn raises it again after closing down
        make_server(jobs, data_dir, port).run()
