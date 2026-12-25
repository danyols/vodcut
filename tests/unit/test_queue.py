"""The job queue's promises, on an in-memory Redis: no job is lost, none is finished twice."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import fakeredis
import pytest
from pydantic import ValidationError

from vodcut.api.jobs import Clip, Job, JobRequest, JobState, Lane
from vodcut.api.queue import HEARTBEAT_TTL_S, MAX_ATTEMPTS, JobQueue, LostJobError

REQUEST = JobRequest(vod="123")
CLIP = Clip(rank=1, start_s=10.0, end_s=40.0, file="clip_01.mp4")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def redis() -> Any:
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def queue(redis: Any, clock: Clock) -> JobQueue:
    return JobQueue(redis, clock=clock)


def claim(queue: JobQueue, lane: Lane, worker: str) -> Job:
    queue.beat(worker)
    job = queue.claim(lane, worker, timeout_s=0.01)
    assert job is not None
    return job


def die(redis: Any, worker: str) -> None:
    """What Redis sees when a worker is killed: its heartbeat runs out."""
    redis.delete(f"vodcut:heartbeat:{worker}")


# --- requests ---------------------------------------------------------------------------


def test_a_request_accepts_a_link_and_keeps_the_id() -> None:
    assert JobRequest(vod="https://www.twitch.tv/videos/2962608313?t=1h").vod == "2962608313"


@pytest.mark.parametrize(
    "bad",
    [
        {"vod": "../../etc"},
        {"vod": "123", "top_k": 0},
        {"vod": "123", "top_k": 1000},
        {"vod": "123", "facecam": (0.9, 0.0, 0.5, 0.5)},
        {"vod": "123", "video": "C:/secret.mp4"},
    ],
)
def test_bad_requests_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        JobRequest(**bad)


# --- the normal path --------------------------------------------------------------------


def test_a_job_goes_through_both_lanes(queue: JobQueue) -> None:
    job = queue.submit(REQUEST)
    assert (job.state, job.lane) == (JobState.QUEUED, Lane.CPU)
    assert queue.claim(Lane.GPU, "g", timeout_s=0.01) is None

    first = claim(queue, Lane.CPU, "c")
    assert (first.id, first.state, first.attempts) == (job.id, JobState.RUNNING, 1)
    queue.advance(first, "c", timings=[{"stage": "scoring", "seconds": 1.0}])

    second = claim(queue, Lane.GPU, "g")
    assert (second.id, second.attempts) == (job.id, 1)  # each lane gets its own attempts
    queue.finish(second, "g", clips=[CLIP], timings=[{"stage": "encode", "seconds": 2.0}])

    done = queue.get(job.id)
    assert done is not None
    assert (done.state, done.clips) == (JobState.DONE, [CLIP])
    assert [t["stage"] for t in done.timings] == ["scoring", "encode"]


def test_first_in_first_out(queue: JobQueue) -> None:
    ids = [queue.submit(REQUEST).id for _ in range(3)]
    assert [claim(queue, Lane.CPU, f"w{i}").id for i in range(3)] == ids


def test_an_unknown_job_is_none(queue: JobQueue) -> None:
    assert queue.get("nope") is None


# --- failures ---------------------------------------------------------------------------


def test_a_failed_job_waits_and_is_tried_again(queue: JobQueue, clock: Clock) -> None:
    queue.submit(REQUEST)
    job = claim(queue, Lane.CPU, "w")
    queue.fail(job, "w", "network down", retry=True)
    waiting = queue.get(job.id)
    assert waiting is not None
    assert (waiting.state, waiting.error) == (JobState.QUEUED, "network down")

    queue.maintain()
    assert queue.claim(Lane.CPU, "w", timeout_s=0.01) is None  # not yet
    clock.now += 60
    queue.maintain()
    again = claim(queue, Lane.CPU, "w")
    assert (again.id, again.attempts) == (job.id, 2)


def test_the_last_attempt_fails_the_job(queue: JobQueue, clock: Clock) -> None:
    job = queue.submit(REQUEST)
    for _ in range(MAX_ATTEMPTS):
        clock.now += 3600
        queue.maintain()
        queue.fail(claim(queue, Lane.CPU, "w"), "w", "still down", retry=True)
    clock.now += 3600
    queue.maintain()
    assert queue.claim(Lane.CPU, "w", timeout_s=0.01) is None
    failed = queue.get(job.id)
    assert failed is not None
    assert (failed.state, failed.error) == (JobState.FAILED, "still down")


def test_an_error_that_cannot_go_away_is_not_retried(queue: JobQueue) -> None:
    queue.submit(REQUEST)
    job = claim(queue, Lane.CPU, "w")
    queue.fail(job, "w", "video too short", retry=False)
    failed = queue.get(job.id)
    assert failed is not None
    assert failed.state is JobState.FAILED


def test_success_clears_an_earlier_error(queue: JobQueue, clock: Clock) -> None:
    queue.submit(REQUEST)
    queue.fail(claim(queue, Lane.CPU, "w"), "w", "blip", retry=True)
    clock.now += 60
    queue.maintain()
    job = claim(queue, Lane.CPU, "w")
    queue.advance(job, "w", timings=[])
    moved = queue.get(job.id)
    assert moved is not None
    assert (moved.error, moved.lane, moved.attempts) == (None, Lane.GPU, 0)


# --- dead workers -----------------------------------------------------------------------


def test_a_dead_workers_job_goes_to_the_front_of_the_queue(queue: JobQueue, redis: Any) -> None:
    first = queue.submit(REQUEST)
    queue.submit(REQUEST)
    claim(queue, Lane.CPU, "dead")
    queue.maintain()
    assert queue.get(first.id).state is JobState.RUNNING  # type: ignore[union-attr]  # alive: left alone
    die(redis, "dead")
    queue.maintain()
    rescued = claim(queue, Lane.CPU, "alive")
    assert (rescued.id, rescued.attempts) == (first.id, 2)


def test_a_job_that_keeps_killing_workers_is_given_up(queue: JobQueue, redis: Any) -> None:
    job = queue.submit(REQUEST)
    for n in range(MAX_ATTEMPTS):
        claim(queue, Lane.CPU, f"w{n}")
        die(redis, f"w{n}")
        queue.maintain()
    failed = queue.get(job.id)
    assert failed is not None
    assert failed.state is JobState.FAILED
    assert "worker" in (failed.error or "")
    assert queue.claim(Lane.CPU, "w", timeout_s=0.01) is None


@pytest.mark.parametrize(
    "report",
    [
        lambda q, job: q.advance(job, "slow", timings=[]),
        lambda q, job: q.fail(job, "slow", "late", retry=True),
        lambda q, job: q.release(job, "slow"),
    ],
)
def test_a_worker_presumed_dead_cannot_report_on_its_old_job(
    queue: JobQueue, redis: Any, report: Callable[[JobQueue, Job], None]
) -> None:
    """A PC that slept: the job was handed on, so the first worker's result must not count."""
    queue.submit(REQUEST)
    old = claim(queue, Lane.CPU, "slow")
    die(redis, "slow")
    queue.maintain()
    new = claim(queue, Lane.CPU, "other")
    with pytest.raises(LostJobError):
        report(queue, old)
    queue.advance(new, "other", timings=[])
    assert redis.llen("vodcut:queue:gpu") == 1


def test_a_worker_picks_up_its_own_unreported_job_first(queue: JobQueue) -> None:
    """Redis went away before the result was saved, or before the claim was answered."""
    first = queue.submit(REQUEST)
    queue.submit(REQUEST)
    claim(queue, Lane.CPU, "w")
    assert claim(queue, Lane.CPU, "w").id == first.id


def test_a_stopped_worker_hands_its_job_back_without_using_an_attempt(queue: JobQueue) -> None:
    queue.submit(REQUEST)
    queue.release(claim(queue, Lane.CPU, "w"), "w")
    assert claim(queue, Lane.CPU, "x").attempts == 1


def test_the_heartbeat_expires_by_itself(queue: JobQueue, redis: Any) -> None:
    queue.beat("w")
    assert 0 < redis.ttl("vodcut:heartbeat:w") <= HEARTBEAT_TTL_S


# --- one GPU worker at a time -----------------------------------------------------------


def test_only_one_worker_holds_the_gpu(queue: JobQueue, redis: Any) -> None:
    assert queue.hold_gpu("a")
    assert queue.hold_gpu("a")  # renewing
    assert not queue.hold_gpu("b")
    queue.release_gpu("b")  # not b's to release
    assert not queue.hold_gpu("b")
    assert 0 < redis.ttl("vodcut:gpu") <= HEARTBEAT_TTL_S
    queue.release_gpu("a")
    assert queue.hold_gpu("b")


def test_attempts_are_limited_even_if_no_result_ever_gets_through(queue: JobQueue) -> None:
    job = queue.submit(REQUEST)
    for _ in range(MAX_ATTEMPTS):
        claim(queue, Lane.CPU, "w")  # and then Redis fails before the report, every time
    assert queue.claim(Lane.CPU, "w", timeout_s=0.01) is None
    failed = queue.get(job.id)
    assert failed is not None
    assert failed.state is JobState.FAILED


def test_a_rescue_in_the_middle_of_a_report_wins(
    queue: JobQueue, redis: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report has checked that it owns the job; then the job is taken away; then it writes."""
    job = queue.submit(REQUEST)
    old = claim(queue, Lane.CPU, "slow")
    die(redis, "slow")
    real = JobQueue._load
    rescued: list[int] = []

    def load(client: Any, job_id: str) -> Job | None:
        if not rescued:
            rescued.append(1)
            queue.maintain()
        return real(client, job_id)

    monkeypatch.setattr(JobQueue, "_load", staticmethod(load))
    with pytest.raises(LostJobError):
        queue.advance(old, "slow", timings=[])
    now = queue.get(job.id)
    assert now is not None
    assert (now.lane, now.state) == (Lane.CPU, JobState.QUEUED)
    assert redis.lrange("vodcut:queue:cpu", 0, -1) == [job.id]
    assert redis.llen("vodcut:queue:gpu") == 0
