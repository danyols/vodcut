"""Stage-level timing.

Every pipeline stage (download, decode, ASR, scoring, encode) runs inside ``stage(...)``.
That gives one structured log line per stage and, optionally, a list of timings the caller
can attach to a job record or a benchmark result. Benchmarks and the job API both read
from this one mechanism, so the numbers in BENCHMARKS.md are the same numbers a job reports.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger("vodcut.timing")


@dataclass
class StageTiming:
    name: str
    seconds: float = 0.0
    ok: bool = True
    error: str | None = None
    job_id: str | None = None

    def as_log_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"event": "stage", "stage": self.name}
        if self.job_id is not None:
            payload["job_id"] = self.job_id
        payload["seconds"] = self.seconds
        payload["ok"] = self.ok
        if self.error is not None:
            payload["error"] = self.error
        return payload


@contextmanager
def stage(
    name: str,
    *,
    job_id: str | None = None,
    sink: list[StageTiming] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Iterator[StageTiming]:
    """Time a block of work. Failures are recorded, logged, and re-raised.

    ``clock`` is injectable so tests can control time exactly. The default,
    ``perf_counter``, is monotonic: unlike ``time.time`` it cannot jump if the system
    clock is adjusted mid-run.
    """
    timing = StageTiming(name=name, job_id=job_id)
    start = clock()
    try:
        yield timing
    except BaseException as exc:
        timing.ok = False
        timing.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        timing.seconds = clock() - start
        if sink is not None:
            sink.append(timing)
        logger.info(json.dumps(timing.as_log_payload()))
