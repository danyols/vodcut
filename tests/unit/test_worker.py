"""The worker loop on an in-memory Redis, with stand-ins for the real work."""

from __future__ import annotations

import socket
import threading
from typing import Any

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from typer.testing import CliRunner

from vodcut import cli
from vodcut.api import worker as worker_module
from vodcut.api.jobs import Clip, Job, JobRequest, JobState, Lane
from vodcut.api.queue import JobQueue
from vodcut.api.worker import CLAIM_WAIT_S, Worker
from vodcut.ingest.media import MediaError
from vodcut.timing import StageTiming, stage

CLIP = Clip(rank=1, start_s=0, end_s=30, file="a.mp4")


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module, "CLAIM_WAIT_S", 0.02)


@pytest.fixture
def queue() -> JobQueue:
    return JobQueue(fakeredis.FakeRedis(decode_responses=True))


def works(job: Job, timings: list[StageTiming]) -> list[Clip]:
    with stage("work", sink=timings):
        return [CLIP] if job.lane is Lane.GPU else []


def state(queue: JobQueue, job: Job) -> Job:
    now = queue.get(job.id)
    assert now is not None
    return now


def test_two_workers_finish_a_job(queue: JobQueue) -> None:
    job = queue.submit(JobRequest(vod="1"))
    assert Worker(queue, Lane.CPU, works).step()
    assert Worker(queue, Lane.GPU, works).step()
    done = state(queue, job)
    assert (done.state, done.clips) == (JobState.DONE, [CLIP])
    assert [t["stage"] for t in done.timings] == ["work", "work"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError("the video is too short"), JobState.FAILED),
        (MediaError("ffmpeg failed: out of memory"), JobState.QUEUED),
    ],
)
def test_only_errors_that_may_go_away_are_retried(
    queue: JobQueue, error: Exception, expected: JobState
) -> None:
    def breaks(job: Job, timings: list[StageTiming]) -> list[Clip]:
        raise error

    job = queue.submit(JobRequest(vod="1"))
    Worker(queue, Lane.CPU, breaks).step()
    now = state(queue, job)
    assert (now.state, now.error) == (expected, str(error))


def test_an_error_does_not_reveal_a_stream_url(queue: JobQueue) -> None:
    def breaks(job: Job, timings: list[StageTiming]) -> list[Clip]:
        raise RuntimeError("cannot open https://x.net/a.m3u8?token=SECRET")

    job = queue.submit(JobRequest(vod="1"))
    Worker(queue, Lane.CPU, breaks).step()
    assert "SECRET" not in (state(queue, job).error or "")


def test_ctrl_c_hands_the_job_back(queue: JobQueue) -> None:
    def interrupted(job: Job, timings: list[StageTiming]) -> list[Clip]:
        raise KeyboardInterrupt

    job = queue.submit(JobRequest(vod="1"))
    with pytest.raises(KeyboardInterrupt):
        Worker(queue, Lane.CPU, interrupted).run()
    now = state(queue, job)
    assert (now.state, now.attempts) == (JobState.QUEUED, 0)


def test_ctrl_c_stops_the_worker_even_if_redis_is_gone(
    queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(job: Job, timings: list[StageTiming]) -> list[Clip]:
        raise KeyboardInterrupt

    def gone(*args: Any) -> None:
        raise RedisConnectionError("gone")

    queue.submit(JobRequest(vod="1"))
    monkeypatch.setattr(queue, "release", gone)
    with pytest.raises(KeyboardInterrupt):
        Worker(queue, Lane.CPU, interrupted).run()


def test_a_second_gpu_worker_waits_its_turn(queue: JobQueue) -> None:
    job = queue.submit(JobRequest(vod="1"))
    Worker(queue, Lane.CPU, works).step()
    assert queue.hold_gpu("someone else")
    second = Worker(queue, Lane.GPU, works)
    assert not second.step()
    queue.release_gpu("someone else")
    assert second.step()
    assert state(queue, job).state is JobState.DONE


def test_the_worker_survives_redis_going_away(queue: JobQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even at the worst moment: the work is done but the result cannot be saved."""
    real = queue.advance
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RedisConnectionError("gone")
        real(*args, **kwargs)
        worker.stop()

    monkeypatch.setattr(queue, "advance", flaky)
    job = queue.submit(JobRequest(vod="1"))
    worker = Worker(queue, Lane.CPU, works)
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert state(queue, job).lane is Lane.GPU


def test_a_long_job_keeps_its_heartbeat(queue: JobQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module, "BEAT_S", 0.02)
    beaten = threading.Event()
    real = queue.maintain

    def maintain() -> None:
        real()
        beaten.set()

    def long(job: Job, timings: list[StageTiming]) -> list[Clip]:
        redis.delete(*keys)
        beaten.clear()
        try:
            assert beaten.wait(5), "no heartbeat while working"
            assert redis.exists(*keys) == 2, "the heartbeat and the GPU must be renewed"
        finally:
            worker.stop()  # or a failure here would leave the worker waiting for more jobs
        return []

    redis = queue._redis
    keys = ("vodcut:heartbeat:w", "vodcut:gpu")
    job = queue.submit(JobRequest(vod="1"))
    Worker(queue, Lane.CPU, works).step()
    monkeypatch.setattr(queue, "maintain", maintain)
    worker = Worker(queue, Lane.GPU, long, name="w")
    worker.run()
    assert state(queue, job).state is JobState.DONE


def test_a_gpu_worker_that_lost_the_gpu_hands_its_job_on(
    queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its result could not be saved, and after the outage another worker has the GPU."""
    job = queue.submit(JobRequest(vod="1"))
    Worker(queue, Lane.CPU, works).step()
    first, second = Worker(queue, Lane.GPU, works), Worker(queue, Lane.GPU, works)

    def gone(*args: Any) -> None:
        raise RedisConnectionError("gone")

    with monkeypatch.context() as outage:
        outage.setattr(queue, "finish", gone)
        with pytest.raises(RedisConnectionError):
            first.step()
    queue.release_gpu(first.name)  # what expiry does during a long outage
    assert queue.hold_gpu(second.name)
    assert not first.step()
    assert second.step()
    assert state(queue, job).state is JobState.DONE


def test_a_redis_that_never_answers_is_an_error_not_a_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.REDIS_TIMEOUT_S > 2 * CLAIM_WAIT_S  # or waiting for a job would look like a dead Redis
    monkeypatch.setattr(cli, "REDIS_TIMEOUT_S", 0.1)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"redis://127.0.0.1:{silent.getsockname()[1]}/0"
        result = CliRunner().invoke(cli.app, ["worker", "cpu", "--redis-url", url])
    assert result.exit_code == 1
    assert "not reachable" in result.output


def test_redis_not_running_names_the_command_to_start_it() -> None:
    result = CliRunner().invoke(cli.app, ["serve", "--redis-url", "redis://127.0.0.1:1/0"])
    assert result.exit_code == 1
    assert "docker compose up -d redis" in result.output
