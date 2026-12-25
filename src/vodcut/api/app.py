"""The HTTP API. It only talks to Redis and hands out finished files; workers do the work."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from vodcut.api.jobs import Clip, Job, JobRequest
from vodcut.api.stages import clips_folder

logger = logging.getLogger("vodcut.api")

LOCAL_HOSTS = ("localhost", "127.0.0.1")


class JobStore(Protocol):
    """Where jobs go: the Redis queue, or the list of the simple mode."""

    def submit(self, request: JobRequest) -> Job: ...
    def get(self, job_id: str) -> Job | None: ...


def create_app(
    queue: JobStore,
    data_dir: Path,
    hosts: Sequence[str] = LOCAL_HOSTS,
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]] | None = None,
) -> FastAPI:
    app = FastAPI(title="vodcut", description="Highlight clips from Twitch VODs.", lifespan=lifespan)
    # There is no login, so a web page the user visits must not reach this through a domain
    # name that it points at 127.0.0.1 (DNS rebinding).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    @app.exception_handler(RedisConnectionError)
    @app.exception_handler(RedisTimeoutError)
    def redis_down(request: Request, exc: Exception) -> JSONResponse:
        logger.warning("Redis is not reachable: %s", exc)
        return JSONResponse({"detail": "Redis is not reachable; run `vodcut doctor`"}, status_code=503)

    def find(job_id: str) -> Job:
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.post("/jobs", status_code=202)
    def submit(request: JobRequest, response: Response) -> Job:
        job = queue.submit(request)
        response.headers["Location"] = f"/jobs/{job.id}"
        return job

    @app.get("/jobs/{job_id}")
    def status(job_id: str) -> Job:
        return find(job_id)

    @app.get("/jobs/{job_id}/clips")
    def clips(job_id: str) -> list[Clip]:
        """Empty until the job is done."""
        return find(job_id).clips

    @app.get("/jobs/{job_id}/clips/{name}")
    def clip_file(job_id: str, name: str) -> FileResponse:
        # Only names recorded in the job are served, so the URL cannot reach other files.
        if name not in {clip.file for clip in find(job_id).clips}:
            raise HTTPException(404, "no such clip")
        path = clips_folder(data_dir, job_id) / name
        if not path.is_file():
            raise HTTPException(410, "the clip was deleted")
        return FileResponse(path, media_type="video/mp4", filename=name)

    return app
