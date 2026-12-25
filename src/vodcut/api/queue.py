"""A reliable job queue on Redis.

Keys (all under ``vodcut:``):

    job:<id>                  the job as JSON
    queue:<lane>              list of waiting job IDs; new ones go in left, work leaves right
    processing:<lane>:<worker>  the job a worker is on
    heartbeat:<worker>        exists while the worker is alive; expires by itself
    delayed                   sorted set of failed jobs, by when to try them again
    gpu                       which worker owns the GPU; expires by itself

The delivery promise is at-least-once. BLMOVE takes a job off the queue and puts it on the
worker's own list in one step, so a job is always on some list. If a worker dies, its
heartbeat expires and ``maintain`` (which every worker runs) puts its job back. A job can
therefore run twice, so the stages must be safe to repeat.

Owning a job means having it on your processing list. Every report checks that in the same
transaction that changes the job, so a worker that was presumed dead cannot overwrite the
work of the one that took over.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from vodcut.api.jobs import Clip, Job, JobRequest, JobState, Lane

PREFIX = "vodcut:"
HEARTBEAT_TTL_S = 30
MAX_ATTEMPTS = 3
RETRY_DELAY_S = 10.0  # doubled for each further attempt


class LostJobError(RuntimeError):
    """The job was given to another worker, because this one looked dead."""


def _queue(lane: Lane) -> str:
    return f"{PREFIX}queue:{lane}"


def _processing(lane: Lane, worker: str) -> str:
    return f"{PREFIX}processing:{lane}:{worker}"


def _job(job_id: str) -> str:
    return f"{PREFIX}job:{job_id}"


def _heartbeat(worker: str) -> str:
    return f"{PREFIX}heartbeat:{worker}"


DELAYED = f"{PREFIX}delayed"
GPU = f"{PREFIX}gpu"


class JobQueue:
    """``redis`` must be created with ``decode_responses=True``."""

    def __init__(self, redis: Any, clock: Callable[[], float] = time.time) -> None:
        self._redis = redis
        self._clock = clock

    # --- for the API ---

    def submit(self, request: JobRequest) -> Job:
        now = self._clock()
        job = Job(id=uuid.uuid4().hex, request=request, created_at=now, updated_at=now)
        with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(_job(job.id), job.model_dump_json())
            pipe.lpush(_queue(job.lane), job.id)
            pipe.execute()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._load(self._redis, job_id)

    # --- for workers ---

    def claim(self, lane: Lane, worker: str, timeout_s: float) -> Job | None:
        """Wait up to ``timeout_s`` for a job and take it."""
        self.hand_back(lane, worker)
        mine = _processing(lane, worker)
        job_id = self._redis.blmove(_queue(lane), mine, timeout_s, "RIGHT", "LEFT")
        if job_id is None:
            return None
        if self.get(job_id) is None:  # its record was deleted: nothing left to do
            self._redis.lrem(mine, 1, job_id)
            return None

        def start(job: Job) -> None:
            job.state = JobState.RUNNING
            job.attempts += 1

        return self._change(job_id, lane, worker, start)

    def hand_back(self, lane: Lane, worker: str) -> None:
        """Give up what is on an idle worker's list: a job whose claim or result never got through.

        The worker is alive, so nobody else would rescue it.
        """
        mine = _processing(lane, worker)
        if self._redis.exists(mine):
            self._redis.transaction(lambda pipe: self._requeue_all(pipe, mine), mine)

    def advance(self, job: Job, worker: str, timings: list[dict[str, Any]]) -> None:
        """The CPU part is done: on to the GPU queue."""

        def change(now: Job) -> None:
            now.state, now.lane, now.attempts, now.error = JobState.QUEUED, Lane.GPU, 0, None
            now.timings += timings

        self._change(job.id, job.lane, worker, change, lambda pipe, _: pipe.lpush(_queue(Lane.GPU), job.id))

    def finish(self, job: Job, worker: str, clips: list[Clip], timings: list[dict[str, Any]]) -> None:
        def change(now: Job) -> None:
            now.state, now.error, now.clips = JobState.DONE, None, clips
            now.timings += timings

        self._change(job.id, job.lane, worker, change, _nothing)

    def fail(
        self,
        job: Job,
        worker: str,
        error: str,
        retry: bool,
        timings: list[dict[str, Any]] | None = None,
    ) -> None:
        """Try again later, or give up if that is pointless or was tried often enough."""

        def change(now: Job) -> None:
            again = retry and now.attempts < MAX_ATTEMPTS
            now.state, now.error = JobState.QUEUED if again else JobState.FAILED, error
            now.timings += timings or []

        def then(pipe: Any, now: Job) -> None:
            if now.state is JobState.QUEUED:
                delay_s = RETRY_DELAY_S * 2 ** (now.attempts - 1)
                pipe.zadd(DELAYED, {job.id: self._clock() + delay_s})

        self._change(job.id, job.lane, worker, change, then)

    def release(self, job: Job, worker: str) -> None:
        """Hand a job back unfinished, because the worker is being stopped."""

        def change(now: Job) -> None:
            now.state = JobState.QUEUED
            now.attempts -= 1

        self._change(job.id, job.lane, worker, change, lambda pipe, _: pipe.rpush(_queue(job.lane), job.id))

    def beat(self, worker: str) -> None:
        self._redis.set(_heartbeat(worker), "1", ex=HEARTBEAT_TTL_S)

    def retire(self, worker: str) -> None:
        self._redis.delete(_heartbeat(worker))

    def hold_gpu(self, worker: str) -> bool:
        """Take or renew the GPU. False: another worker has it."""
        if self._redis.set(GPU, worker, nx=True, ex=HEARTBEAT_TTL_S):
            return True

        def renew(pipe: Any) -> bool:
            mine = bool(pipe.get(GPU) == worker)
            pipe.multi()
            if mine:
                pipe.expire(GPU, HEARTBEAT_TTL_S)
            return mine

        return bool(self._redis.transaction(renew, GPU, value_from_callable=True))

    def release_gpu(self, worker: str) -> None:
        def drop(pipe: Any) -> None:
            mine = pipe.get(GPU) == worker
            pipe.multi()
            if mine:
                pipe.delete(GPU)

        self._redis.transaction(drop, GPU)

    # --- upkeep, safe to run from every worker at once ---

    def maintain(self) -> None:
        """Queue the failed jobs whose wait is over, and the jobs of dead workers."""
        for job_id in self._redis.zrangebyscore(DELAYED, "-inf", self._clock()):
            self._redis.transaction(lambda pipe, job_id=job_id: self._undelay(pipe, job_id), DELAYED)
        for key in list(self._redis.scan_iter(match=f"{PREFIX}processing:*")):
            worker = key.removeprefix(f"{PREFIX}processing:").split(":", 1)[1]
            self._redis.transaction(
                lambda pipe, key=key, worker=worker: self._rescue(pipe, key, worker), key, _heartbeat(worker)
            )

    def _undelay(self, pipe: Any, job_id: str) -> None:
        waiting = pipe.zscore(DELAYED, job_id) is not None
        job = self._load(pipe, job_id)
        pipe.multi()
        if waiting:
            pipe.zrem(DELAYED, job_id)
            if job is not None:
                pipe.lpush(_queue(job.lane), job_id)

    def _rescue(self, pipe: Any, key: str, worker: str) -> None:
        if pipe.exists(_heartbeat(worker)):
            pipe.multi()
        else:
            self._requeue_all(pipe, key)

    def _requeue_all(self, pipe: Any, key: str) -> None:
        jobs = [self._load(pipe, job_id) for job_id in pipe.lrange(key, 0, -1)]
        pipe.multi()
        for job in jobs:
            if job is None:
                continue
            if job.attempts >= MAX_ATTEMPTS:
                job.state = JobState.FAILED
                job.error = (
                    f"gave up after {job.attempts} attempts: the worker stopped or lost its connection"
                )
            else:
                job.state = JobState.QUEUED
                pipe.rpush(_queue(job.lane), job.id)
            self._save(pipe, job)
        pipe.delete(key)

    # --- shared ---

    @staticmethod
    def _load(redis: Any, job_id: str) -> Job | None:
        text = redis.get(_job(job_id))
        return None if text is None else Job.model_validate_json(text)

    def _save(self, pipe: Any, job: Job) -> None:
        job.updated_at = self._clock()
        pipe.set(_job(job.id), job.model_dump_json())

    def _change(
        self,
        job_id: str,
        lane: Lane,
        worker: str,
        change: Callable[[Job], None],
        then: Callable[[Any, Job], object] | None = None,
    ) -> Job:
        """Change a job this worker owns. With ``then``, also let go of it.

        All or nothing: if the worker's list or the job changes meanwhile, it starts over.
        """
        mine = _processing(lane, worker)

        def attempt(pipe: Any) -> Job:
            owned = pipe.lpos(mine, job_id) is not None
            job = self._load(pipe, job_id) if owned else None
            if job is None:
                raise LostJobError(job_id)
            pipe.multi()
            change(job)
            self._save(pipe, job)
            if then is not None:
                pipe.lrem(mine, 1, job_id)
                then(pipe, job)
            return job

        result: Job = self._redis.transaction(attempt, mine, _job(job_id), value_from_callable=True)
        return result


def _nothing(pipe: Any, job: Job) -> None:
    pass
