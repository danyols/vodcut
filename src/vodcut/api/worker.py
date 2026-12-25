"""A worker: takes jobs from one lane, one at a time, until it is stopped."""

from __future__ import annotations

import logging
import os
import socket
import threading
import uuid
from collections.abc import Callable
from contextlib import suppress

from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from vodcut.api.jobs import Clip, Job, Lane
from vodcut.api.queue import HEARTBEAT_TTL_S, JobQueue, LostJobError
from vodcut.ingest.media import hide_urls
from vodcut.timing import StageTiming

logger = logging.getLogger("vodcut.worker")

REDIS_DOWN = (RedisConnectionError, RedisTimeoutError)
CLAIM_WAIT_S = 2.0  # short, so that Ctrl+C is noticed
BEAT_S = HEARTBEAT_TTL_S / 6  # several may be missed before the worker counts as dead

# Does the job's current lane, adds to the timings, returns the clips (GPU lane only).
Work = Callable[[Job, list[StageTiming]], list[Clip]]


def worker_name(lane: Lane) -> str:
    """Unique per process, so a restarted worker is never mistaken for the one that died."""
    return f"{lane}-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


class Worker:
    def __init__(self, queue: JobQueue, lane: Lane, work: Work, name: str | None = None) -> None:
        self._queue = queue
        self._lane = lane
        self._work = work
        self.name = name or worker_name(lane)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        """Work until ``stop`` or Ctrl+C. A job in progress is then handed back."""
        beats = threading.Thread(target=self._keep_beating, name="heartbeat", daemon=True)
        beats.start()
        logger.info("%s is ready", self.name)
        try:
            while not self._stop.is_set():
                try:
                    if not self.step():
                        self._stop.wait(0.1)
                except REDIS_DOWN as exc:
                    logger.warning("Redis is not reachable, trying again: %s", exc)
                    self._stop.wait(CLAIM_WAIT_S)
        finally:
            self._stop.set()
            beats.join(timeout=BEAT_S)
            self._leave()

    def step(self) -> bool:
        """Do one job if there is one."""
        self._queue.beat(self.name)
        # The speech model stays in GPU memory between jobs, so the GPU belongs to a worker
        # and not to a job. A second GPU worker waits here, ready to take over.
        if self._lane is Lane.GPU and not self._queue.hold_gpu(self.name):
            self._queue.hand_back(self._lane, self.name)
            self._stop.wait(CLAIM_WAIT_S)
            return False
        try:
            job = self._queue.claim(self._lane, self.name, CLAIM_WAIT_S)
            if job is None:
                return False
            logger.info("job %s: %s lane, attempt %d", job.id, job.lane, job.attempts)
            self._do(job)
        except LostJobError as exc:
            logger.warning("job %s was given to another worker", exc)
        return True

    def _do(self, job: Job) -> None:
        timings: list[StageTiming] = []

        def spent() -> list[dict[str, object]]:
            return [{"stage": t.name, "seconds": round(t.seconds, 4), "ok": t.ok} for t in timings]

        try:
            clips = self._work(job, timings)
        except KeyboardInterrupt:
            # If this fails, the job is rescued once the heartbeat has expired. Stopping matters more.
            with suppress(LostJobError, *REDIS_DOWN):
                self._queue.release(job, self.name)
            raise
        except Exception as exc:  # whatever it is, it must not take the worker down
            message = hide_urls(str(exc)) or type(exc).__name__
            # A ValueError is about the input (say, a video shorter than one clip), and the
            # input will not change. Anything else may be the network, the disk or the GPU.
            retry = not isinstance(exc, ValueError)
            logger.warning("job %s failed: %s: %s", job.id, type(exc).__name__, message)
            self._queue.fail(job, self.name, message, retry, spent())
            return
        if job.lane is Lane.CPU:
            self._queue.advance(job, self.name, spent())
        else:
            self._queue.finish(job, self.name, clips, spent())
        logger.info("job %s: %s lane done", job.id, job.lane)

    def _keep_beating(self) -> None:
        """In its own thread, because a download can keep the main one busy for an hour."""
        while not self._stop.wait(BEAT_S):
            try:
                self._queue.beat(self.name)
                if self._lane is Lane.GPU:
                    self._queue.hold_gpu(self.name)
                self._queue.maintain()
            except Exception as exc:  # a missed beat is harmless; a dead thread is not
                logger.warning("heartbeat failed: %s", exc)

    def _leave(self) -> None:
        with suppress(*REDIS_DOWN):  # both expire by themselves
            self._queue.release_gpu(self.name)
            self._queue.retire(self.name)
