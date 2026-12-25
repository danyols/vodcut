"""Jobs end to end on the fixture video: HTTP in, clips out, also when a worker is killed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

from vodcut.api import queue as queue_module
from vodcut.api import stages as stages_module
from vodcut.api.app import create_app
from vodcut.api.jobs import Job, JobRequest, JobState, Lane
from vodcut.api.queue import JobQueue
from vodcut.api.stages import Stages, clips_folder, wait_for_vod, write_once
from vodcut.api.worker import Worker
from vodcut.config import RenderConfig, load_scoring_config
from vodcut.core import Window
from vodcut.ingest import media
from vodcut.ingest.download import (
    DownloadError,
    ToolMissingError,
    VodBusyError,
    run_visible,
    vod_lock,
    vod_paths,
)
from vodcut.ingest.media import MediaError
from vodcut.names import save_names
from vodcut.render.captions import Word
from vodcut.render.render import render_clip

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parent.parent / "fixtures" / "fixture.toml"


@pytest.fixture
def data_dir(fixture_video: Path, fixture_chat: Path, tmp_path: Path) -> Path:
    """A data folder where VOD 123 is already downloaded, so no test touches the network."""
    paths = vod_paths(tmp_path, "123")
    paths.video.parent.mkdir(parents=True)
    shutil.copy(fixture_video, paths.video)
    shutil.copy(fixture_chat, paths.chat)
    return tmp_path


def cpu_job(captions: bool = False) -> Job:
    request = JobRequest(vod="123", captions=captions)
    return Job(id=uuid.uuid4().hex, request=request, created_at=0, updated_at=0)


def make_stages(data_dir: Path) -> Stages:
    return Stages(data_dir, load_scoring_config(CONFIG), RenderConfig(encoder="libx264"))


def test_a_job_sent_over_http_produces_clips(data_dir: Path) -> None:
    queue = JobQueue(fakeredis.FakeRedis(decode_responses=True))
    client = TestClient(create_app(queue, data_dir), base_url="http://127.0.0.1")
    url = client.post("/jobs", json={"vod": "123", "captions": False}).headers["Location"]
    stages = make_stages(data_dir)
    for lane in Lane:
        assert Worker(queue, lane, stages.run).step()
    job = client.get(url).json()
    assert (job["state"], job["error"]) == ("done", None)
    assert {"scoring", "check_picture", "encode"} <= {t["stage"] for t in job["timings"]}
    (clip,) = client.get(f"{url}/clips").json()
    assert clip["start_s"] < 18 < 20 < clip["end_s"]  # the planted highlight
    saved = data_dir / "copy.mp4"
    saved.write_bytes(client.get(f"{url}/clips/{clip['file']}").content)
    assert media.probe(saved).height == 1920


def test_a_retry_only_renders_the_missing_clips(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    queue = JobQueue(fakeredis.FakeRedis(decode_responses=True), clock=lambda: now[0])
    job = queue.submit(JobRequest(vod="123", captions=False, top_k=2))
    stages = make_stages(data_dir)
    assert Worker(queue, Lane.CPU, stages.run).step()
    rendered: list[str] = []

    def second_fails(*args: Any) -> None:
        rendered.append(args[3].name)
        if len(rendered) == 2:
            raise MediaError("disk full")
        render_clip(*args)

    monkeypatch.setattr(stages_module, "render_clip", second_fails)
    Worker(queue, Lane.GPU, stages.run).step()
    failed = queue.get(job.id)
    assert failed is not None
    assert (failed.state, failed.error) == (JobState.QUEUED, "disk full")
    now[0] = 1e6
    queue.maintain()
    queue.release_gpu(str(queue._redis.get("vodcut:gpu")))
    Worker(queue, Lane.GPU, stages.run).step()
    done = queue.get(job.id)
    assert done is not None
    assert done.state is JobState.DONE
    first, second, again = rendered
    assert first != second == again


def test_a_second_job_waits_for_the_first_ones_download(tmp_path: Path) -> None:
    waits: list[float] = []
    first = vod_lock(tmp_path)
    first.__enter__()

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        first.__exit__(None, None, None)

    with wait_for_vod(tmp_path, sleep):
        assert len(waits) == 1


# --- a real second process, really killed -------------------------------------------------

STUCK_WORKER = """
import sys, time, redis
from vodcut.api.jobs import Lane
from vodcut.api.queue import JobQueue
from vodcut.api.worker import Worker

def stuck(job, timings):
    print("working", flush=True)
    time.sleep(600)

client = redis.Redis(port=int(sys.argv[1]), decode_responses=True, protocol=2)
Worker(JobQueue(client), Lane.CPU, stuck, name="victim").run()
"""


@pytest.fixture
def redis_port() -> Iterator[int]:
    server = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    # Closing would otherwise wait for every client connection, and some are still open.
    server.daemon_threads, server.block_on_close = True, False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_a_killed_workers_job_is_finished_by_another(
    data_dir: Path, redis_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = redis.Redis(port=redis_port, decode_responses=True, protocol=2)
    queue = JobQueue(client)
    job = queue.submit(JobRequest(vod="123", captions=False))
    victim = subprocess.Popen(
        [sys.executable, "-c", STUCK_WORKER, str(redis_port)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert victim.stdout is not None
        assert victim.stdout.readline().strip() == "working"
        queue.maintain()
        running = queue.get(job.id)
        assert running is not None
        assert running.state is JobState.RUNNING
    finally:
        victim.kill()
        victim.wait()
    # Do not wait the full 30 s: shorten what is left of the dead worker's heartbeat.
    client.expire(f"{queue_module.PREFIX}heartbeat:victim", 1)
    time.sleep(1.5)
    queue.maintain()
    stages = make_stages(data_dir)
    for lane in Lane:
        assert Worker(queue, lane, stages.run).step()
    done = queue.get(job.id)
    assert done is not None
    assert done.state is JobState.DONE
    assert (clips_folder(data_dir, job.id) / done.clips[0].file).is_file()


def test_choosing_clips_holds_the_vod_folder(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []

    def download(*args: Any) -> bool:
        with pytest.raises(VodBusyError), vod_lock(vod_paths(data_dir, "123").video.parent):
            pass
        held.append(True)
        return False

    monkeypatch.setattr(stages_module, "download_video", download)
    make_stages(data_dir).select(cpu_job(), [])
    assert held == [True]


def test_two_workers_may_choose_clips_for_the_same_job_at_once(data_dir: Path) -> None:
    """A worker presumed dead can finish alongside its replacement."""
    target = data_dir / "windows.json"
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for _ in range(100):
                write_once(target, "x" * 5000)
                target.read_text()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert target.read_text() == "x" * 5000
    assert list(data_dir.glob("windows*")) == [target]


def test_a_vod_with_nothing_to_see_fails_with_a_reason(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stages_module, "choose_windows", lambda *args: ([], [Window(0, 6, 1.0)]))
    with pytest.raises(ValueError, match="1 skipped because the picture is dark"):
        make_stages(data_dir).select(cpu_job(), [])


def test_the_next_job_tries_the_gpu_again(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One out-of-memory error must not leave a worker on the CPU until it is restarted."""
    loads: list[str] = []

    class Speech:
        def __init__(self, falls_back: bool) -> None:
            self.device, self.falls_back = "cuda", falls_back

        def expect(self, hotwords: str) -> None:
            pass

        def __call__(self, audio: object) -> list[Word]:
            if self.falls_back:
                self.device = "cpu"
            return []

    def load(*args: str) -> Speech:
        loads.append("load")
        return Speech(falls_back=len(loads) == 1)

    monkeypatch.setattr(stages_module, "load_transcriber", load)
    stages = make_stages(data_dir)
    for _ in range(3):
        job = cpu_job(captions=True)
        stages.select(job, [])
        stages.make_clips(job, [])
    assert len(loads) == 2  # again after the fallback, then kept


def test_leftovers_of_a_killed_render_are_removed(data_dir: Path) -> None:
    stages, job = make_stages(data_dir), cpu_job()
    stages.select(job, [])
    left = clips_folder(data_dir, job.id) / ".render-abc"
    left.mkdir(parents=True)
    (left / "clip.mp4").write_bytes(b"half a clip")
    clips = stages.make_clips(job, [])
    assert [p.name for p in left.parent.iterdir()] == [clips[0].file]


def test_a_job_uses_the_streamers_saved_names(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    heard: list[str] = []
    save_names(data_dir, "jasontheween", ["Lacy"])

    def speech(self: Stages, hotwords: str, *rest: object) -> object:
        heard.append(hotwords)
        return lambda audio: []

    monkeypatch.setattr(Stages, "_speech", speech)
    job = cpu_job(captions=True)
    job.request = JobRequest(vod="123", names="Chibu")
    stages = make_stages(data_dir)
    stages.select(job, [])
    chat = {"streamer": {"login": "jasontheween"}, "comments": []}
    vod_paths(data_dir, "123").chat.write_text(json.dumps(chat))
    stages.make_clips(job, [])
    assert heard[0].endswith(", Lacy, Chibu")


def test_a_vod_that_cannot_be_downloaded_says_what_to_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*args: Any) -> bool:
        raise DownloadError("exit code 1")

    monkeypatch.setattr(stages_module, "download_chat", fails)
    with pytest.raises(DownloadError, match=r"VOD 123\. Check the link.*exit code 1"):
        make_stages(tmp_path).select(cpu_job(), [])


def test_the_simple_mode_does_both_lanes_and_says_what_it_is_doing(data_dir: Path) -> None:
    steps: list[str] = []
    clips = make_stages(data_dir).run_all(cpu_job(), [], steps.append)
    assert len(clips) == 1
    assert "Finding the best moments" in steps
    assert steps[-1] == "Making clip 1 of 1"


def test_downloads_report_progress_only_to_someone_who_asked(tmp_path: Path) -> None:
    """The page gets percentages; a worker in a terminal lets the tool show its own progress."""
    stages = make_stages(tmp_path)
    assert stages._downloading("video") is run_visible
    steps: list[str] = []
    stages.progress = steps.append
    stages._downloading("video")([sys.executable, "-c", "print('[download] 40.0% of 1GiB')"])
    assert steps == ["Downloading the video", "Downloading the video, 40%"]


def test_a_missing_tool_is_not_blamed_on_the_vod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any) -> bool:
        raise ToolMissingError("TwitchDownloaderCLI is not on PATH")

    monkeypatch.setattr(stages_module, "download_chat", missing)
    with pytest.raises(ToolMissingError, match=r"^TwitchDownloaderCLI is not on PATH$"):
        make_stages(tmp_path).select(cpu_job(), [])


def test_a_job_can_choose_its_caption_style(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    styles: list[str] = []
    monkeypatch.setattr(stages_module, "render_clip", lambda *args: styles.append(args[4].caption_style))
    for style in ("big", None):
        job = cpu_job()
        job.request = job.request.model_copy(update={"caption_style": style, "top_k": 1})
        stages = make_stages(data_dir)
        stages.select(job, [])
        stages.make_clips(job, [])
    assert styles == ["big", "plain"]
