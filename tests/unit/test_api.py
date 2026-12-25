"""The HTTP API on an in-memory Redis."""

from __future__ import annotations

from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from vodcut.api.app import create_app
from vodcut.api.jobs import Clip, Lane
from vodcut.api.queue import JobQueue
from vodcut.api.stages import clips_folder

SERVER = fakeredis.FakeServer


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return SERVER()


@pytest.fixture
def queue(server: fakeredis.FakeServer) -> JobQueue:
    return JobQueue(fakeredis.FakeRedis(server=server, decode_responses=True))


@pytest.fixture
def client(queue: JobQueue, tmp_path: Path) -> TestClient:
    return TestClient(create_app(queue, tmp_path), base_url="http://127.0.0.1")


def finish(queue: JobQueue, name: str) -> None:
    job = queue.claim(Lane.CPU, "w", 0.01)
    assert job is not None
    queue.advance(job, "w", [])
    job = queue.claim(Lane.GPU, "w", 0.01)
    assert job is not None
    queue.finish(job, "w", [Clip(rank=1, start_s=0, end_s=30, file=name)], [])


def test_submit_then_ask(client: TestClient) -> None:
    reply = client.post("/jobs", json={"vod": "https://www.twitch.tv/videos/123", "top_k": 3})
    assert reply.status_code == 202
    status = client.get(reply.headers["Location"])
    assert status.json()["state"] == "queued"
    assert status.json()["request"]["vod"] == "123"
    assert client.get(f"/jobs/{reply.json()['id']}/clips").json() == []


@pytest.mark.parametrize("body", [{}, {"vod": "nope"}, {"vod": "1", "video": "C:/x.mp4"}])
def test_a_bad_request_is_refused_and_not_queued(client: TestClient, queue: JobQueue, body: object) -> None:
    assert client.post("/jobs", json=body).status_code == 422
    assert queue.claim(Lane.CPU, "w", 0.01) is None


def test_finished_clips_can_be_downloaded(client: TestClient, queue: JobQueue, tmp_path: Path) -> None:
    job_id = client.post("/jobs", json={"vod": "1"}).json()["id"]
    finish(queue, "clip.mp4")
    folder = clips_folder(tmp_path, job_id)
    folder.mkdir(parents=True)
    (folder / "clip.mp4").write_bytes(b"video")
    (folder.parent / "windows.json").write_text("private")
    assert client.get(f"/jobs/{job_id}/clips").json()[0]["file"] == "clip.mp4"
    assert client.get(f"/jobs/{job_id}/clips/clip.mp4").content == b"video"
    for other in ("other.mp4", "..%2Fwindows.json", "..%5Cwindows.json"):
        assert client.get(f"/jobs/{job_id}/clips/{other}").status_code == 404
    (folder / "clip.mp4").unlink()
    assert client.get(f"/jobs/{job_id}/clips/clip.mp4").status_code == 410


def test_unknown_jobs_are_404(client: TestClient) -> None:
    for path in ("/jobs/x", "/jobs/x/clips", "/jobs/x/clips/a.mp4"):
        assert client.get(path).status_code == 404


def test_redis_down_is_a_503(client: TestClient, server: fakeredis.FakeServer) -> None:
    server.connected = False
    assert client.post("/jobs", json={"vod": "1"}).status_code == 503


def test_other_host_names_are_refused(client: TestClient) -> None:
    assert client.get("/jobs/x", headers={"Host": "evil.example"}).status_code == 400
