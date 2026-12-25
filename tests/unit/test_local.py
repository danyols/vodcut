"""The simple mode: one thread, jobs saved as files. The real work is replaced by stand-ins."""

from __future__ import annotations

import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from vodcut import cli
from vodcut.api import local as local_module
from vodcut.api.jobs import Clip, Job, JobRequest, JobState
from vodcut.api.local import LocalJobs, create_local_app, make_server
from vodcut.api.stages import clips_folder
from vodcut.ingest.download import run_with_percent, vod_lock
from vodcut.timing import StageTiming

CLIP = Clip(rank=1, start_s=0, end_s=30, file="a.mp4")
Report = Callable[[str], None]


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_module, "STOP_WAIT_S", 1.0)


def works(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
    timings.append(StageTiming("work", 1.0))
    return [CLIP]


def wait_for(jobs: LocalJobs, job_id: str, *states: JobState) -> Job:
    end = time.monotonic() + 10
    while time.monotonic() < end:
        job = jobs.get(job_id)
        assert job is not None
        if job.state in states:
            return job
        time.sleep(0.01)
    raise AssertionError(f"not {states} in time")


class Blocked:
    """Work that reports a step and then waits until told to go on."""

    def __init__(self) -> None:
        self.started, self.go = threading.Event(), threading.Event()

    def __call__(self, job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        progress("Downloading the video, 40%")
        self.started.set()
        assert self.go.wait(10)
        progress("next")
        return [CLIP]


def test_jobs_are_done_in_order_and_remembered(tmp_path: Path) -> None:
    order: list[str] = []

    def work(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        order.append(job.request.vod)
        return works(job, timings, progress)

    ticks = iter(range(100))
    jobs = LocalJobs(tmp_path, work, clock=lambda: next(ticks))
    ids = [jobs.submit(JobRequest(vod=vod)).id for vod in ("1", "2", "3")]
    jobs.start()
    done = wait_for(jobs, ids[2], JobState.DONE)
    jobs.stop()
    assert order == ["1", "2", "3"]
    assert (done.clips, done.timings[0]["stage"]) == ([CLIP], "work")
    again = LocalJobs(tmp_path, works)
    assert [job.id for job in again.recent()] == ids[::-1]
    assert again.recent()[0].state is JobState.DONE


def test_an_unfinished_job_goes_on_after_a_restart(tmp_path: Path) -> None:
    blocked = Blocked()
    jobs = LocalJobs(tmp_path, blocked)
    job_id = jobs.submit(JobRequest(vod="1")).id
    jobs.start()
    assert blocked.started.wait(5)
    threading.Timer(0.1, blocked.go.set).start()
    jobs.stop()
    again = LocalJobs(tmp_path, works)
    assert again.recent()[0].state is JobState.QUEUED
    again.start()
    wait_for(again, job_id, JobState.DONE)
    again.stop()


def test_a_tool_ended_by_closing_the_program_is_not_a_failure(tmp_path: Path) -> None:
    """Ctrl+C reaches ffmpeg and yt-dlp first; the program itself hears of it a moment later."""
    dying = threading.Event()

    def work(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        dying.set()
        raise RuntimeError("yt-dlp failed with exit code 1")

    jobs = LocalJobs(tmp_path, work)
    jobs.submit(JobRequest(vod="1"))
    jobs.start()
    assert dying.wait(5)
    jobs.stop()
    assert LocalJobs(tmp_path, works).recent()[0].state is JobState.QUEUED


def test_a_failure_is_shown_and_can_be_tried_again(tmp_path: Path) -> None:
    calls: list[int] = []

    def work(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("cannot open https://x.net/a?token=SECRET")
        return [CLIP]

    jobs = LocalJobs(tmp_path, work)
    job_id = jobs.submit(JobRequest(vod="1")).id
    jobs.start()
    failed = wait_for(jobs, job_id, JobState.FAILED)
    assert failed.error == "cannot open <url>"
    assert jobs.retry(job_id)
    assert wait_for(jobs, job_id, JobState.DONE).error is None
    assert not jobs.retry(job_id)
    jobs.stop()


def test_cancelling(tmp_path: Path) -> None:
    blocked = Blocked()
    jobs = LocalJobs(tmp_path, blocked)
    running, waiting = (jobs.submit(JobRequest(vod=vod)).id for vod in ("1", "2"))
    jobs.start()
    assert blocked.started.wait(5)
    assert jobs.get(running).step == "Downloading the video, 40%"  # type: ignore[union-attr]
    assert jobs.cancel(waiting)
    assert jobs.cancel(running)
    blocked.go.set()
    for job_id in (running, waiting):
        assert wait_for(jobs, job_id, JobState.FAILED).error == "cancelled"
        assert not jobs.cancel(job_id)
    jobs.stop()


def test_a_damaged_job_file_does_not_stop_the_program(tmp_path: Path) -> None:
    folder = tmp_path / "jobs" / "x"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text("{")
    assert LocalJobs(tmp_path, works).recent() == []


def test_the_page_and_its_routes(tmp_path: Path) -> None:
    jobs = LocalJobs(tmp_path, works)
    with TestClient(create_local_app(jobs, tmp_path), base_url="http://127.0.0.1") as client:
        assert "Twitch VOD link" in client.get("/").text
        job_id = client.post("/jobs", json={"vod": "1", "top_k": 5}).json()["id"]
        wait_for(jobs, job_id, JobState.DONE)
        assert client.get("/jobs").json()[0]["clips"][0]["file"] == "a.mp4"
        assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
        assert client.post(f"/jobs/{job_id}/retry").status_code == 409
        assert client.post("/jobs/unknown/cancel").status_code == 409


def test_percentages_are_read_from_a_tools_output(capfd: pytest.CaptureFixture[str]) -> None:
    output = (
        "start\n[download]   1.0% of 4GiB\r[download]   1.4% of 4GiB\r[download]  55.0% of 4GiB\n"
        "[STATUS] - Downloading 100%\nERROR: cannot open https://x/a?u=1%3D\n"
    )
    script = f"import sys; sys.stdout.write({output!r}); sys.exit(3)"
    seen: list[int] = []
    assert run_with_percent(seen.append)([sys.executable, "-c", script]) == 3
    assert seen == [1, 55, 100]
    shown = capfd.readouterr().err
    assert "start" in shown
    assert "ERROR: cannot open" in shown  # a percent sign alone does not make it progress


def test_stopping_a_tool_from_its_progress_ends_it() -> None:
    def stop(percent: int) -> None:
        raise InterruptedError

    script = "import time; print('[download] 5%', flush=True); time.sleep(60)"
    start = time.monotonic()
    with pytest.raises(InterruptedError):
        run_with_percent(stop)([sys.executable, "-c", script])
    assert time.monotonic() - start < 10


def saved(tmp_path: Path) -> Job:
    return LocalJobs(tmp_path, works).recent()[0]


def test_ctrl_c_while_a_clip_is_playing_does_not_fail_the_job(tmp_path: Path) -> None:
    """uvicorn waits for the open response, while Ctrl+C has already ended the job's tool."""
    dying = threading.Event()

    def work(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        assert dying.wait(10)
        raise RuntimeError("yt-dlp failed with exit code 1")

    folder = clips_folder(tmp_path, "old")
    folder.mkdir(parents=True)
    (folder / "a.mp4").write_bytes(b"x" * 50_000_000)
    old = Job(id="old", request=JobRequest(vod="1"), state=JobState.DONE, created_at=0, updated_at=0)
    old.clips = [CLIP]
    (folder.parent / "job.json").write_text(old.model_dump_json())
    jobs = LocalJobs(tmp_path, work)
    job_id = jobs.submit(JobRequest(vod="2")).id
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    server = make_server(jobs, tmp_path, port)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    with socket.create_connection(("127.0.0.1", port)) as player:
        player.sendall(f"GET /jobs/old/clips/a.mp4 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
        assert player.recv(100).startswith(b"HTTP/1.1 200")
        wait_for(jobs, job_id, JobState.RUNNING)
        server.handle_exit(signal.SIGINT, None)
        dying.set()
        thread.join(timeout=15)
    assert not thread.is_alive()
    after = LocalJobs(tmp_path, works).get(job_id)
    assert after is not None
    assert (after.state, after.attempts) == (JobState.QUEUED, 0)


def test_closing_the_app_stops_the_jobs(tmp_path: Path) -> None:
    jobs = LocalJobs(tmp_path, works)
    with TestClient(create_local_app(jobs, tmp_path), base_url="http://127.0.0.1"):
        assert jobs._thread is not None
        assert jobs._thread.is_alive()
    assert not jobs._thread.is_alive()


def test_a_full_disk_does_not_end_the_job_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = LocalJobs(tmp_path, works)
    first, second = (jobs.submit(JobRequest(vod=vod)).id for vod in ("1", "2"))

    def full(self: Path, target: Path) -> None:
        raise OSError("No space left on device")

    with monkeypatch.context() as disk:
        disk.setattr(Path, "replace", full)
        jobs.start()
        wait_for(jobs, first, JobState.DONE)
        wait_for(jobs, second, JobState.DONE)
    jobs.stop()


def test_a_file_that_is_open_for_a_moment_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.replace
    refused: list[int] = []

    def busy(self: Path, target: Path) -> Path:
        if len(refused) < 2:
            refused.append(1)
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    LocalJobs(tmp_path, works).submit(JobRequest(vod="1"))
    assert saved(tmp_path).state is JobState.QUEUED


def test_a_cancelled_job_stays_cancelled_after_closing(tmp_path: Path) -> None:
    """Cancelled while a long step gives no sign of progress, and then the program is closed."""
    blocked = Blocked()
    jobs = LocalJobs(tmp_path, blocked)
    job_id = jobs.submit(JobRequest(vod="1")).id
    jobs.start()
    assert blocked.started.wait(5)
    assert jobs.cancel(job_id)
    jobs.stop()
    assert (saved(tmp_path).state, saved(tmp_path).error) == (JobState.FAILED, "cancelled")
    blocked.go.set()


def test_cancelling_during_the_last_step_counts(tmp_path: Path) -> None:
    started, go = threading.Event(), threading.Event()

    def work(job: Job, timings: list[StageTiming], progress: Report) -> list[Clip]:
        started.set()
        assert go.wait(10)
        return [CLIP]

    jobs = LocalJobs(tmp_path, work)
    job_id = jobs.submit(JobRequest(vod="1")).id
    jobs.start()
    assert started.wait(5)
    assert jobs.cancel(job_id)
    go.set()
    assert wait_for(jobs, job_id, JobState.FAILED, JobState.DONE).error == "cancelled"
    jobs.stop()


def test_a_job_that_keeps_crashing_the_program_is_given_up(tmp_path: Path) -> None:
    jobs = LocalJobs(tmp_path, works)
    job = jobs.submit(JobRequest(vod="1"))
    file = tmp_path / "jobs" / job.id / "job.json"
    for attempts, state in ((2, JobState.QUEUED), (3, JobState.FAILED)):
        crashed = job.model_copy(update={"state": JobState.RUNNING, "attempts": attempts})
        file.write_text(crashed.model_dump_json())
        assert saved(tmp_path).state is state


def test_an_unfinished_job_is_listed_however_old(tmp_path: Path) -> None:
    ticks = iter(range(100))
    jobs = LocalJobs(tmp_path, works, clock=lambda: next(ticks))
    ids = [jobs.submit(JobRequest(vod=str(n))).id for n in range(5)]
    for job_id in ids[1:]:
        jobs.cancel(job_id)
    assert [job.id for job in jobs.recent(limit=2)] == [ids[4], ids[3], ids[0]]


def test_other_websites_cannot_use_the_local_app(tmp_path: Path) -> None:
    jobs = LocalJobs(tmp_path, works)
    client = TestClient(create_local_app(jobs, tmp_path), base_url="http://127.0.0.1")
    body = '{"vod": "1"}'
    for kind in ("text/plain", "application/x-www-form-urlencoded"):  # what a browser sends unasked
        assert client.post("/jobs", content=body, headers={"Content-Type": kind}).status_code == 422
    assert client.get("/jobs", headers={"Host": "evil.example"}).status_code == 400
    assert "frame-ancestors 'none'" in client.get("/").headers["Content-Security-Policy"]
    assert jobs.recent() == []


def test_the_command_refuses_a_second_copy(tmp_path: Path) -> None:
    with vod_lock(tmp_path / "jobs"):
        args = ["app", "--no-browser", "--port", "8139", "--data-dir", str(tmp_path)]
        result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1
    assert "already open" in result.output


def test_the_command_starts_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[tuple[Path, int]] = []
    monkeypatch.setattr(local_module, "run_local", lambda jobs, data_dir, port: ran.append((data_dir, port)))
    args = ["app", "--no-browser", "--port", "8139"]
    result = CliRunner().invoke(cli.app, args, env={"VODCUT_DATA_DIR": str(tmp_path)})
    assert result.exit_code == 0, result.output
    assert ran == [(tmp_path, 8139)]
