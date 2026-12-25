"""Timing one piece of work several times. No I/O of its own."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

WARM_RUNS = 3


@dataclass(frozen=True)
class Case:
    """One way (``variant``) of doing one job (``stage``) on ``media_s`` seconds of video."""

    stage: str
    variant: str
    media_s: float
    work: Callable[[], str | None]  # may return a note about what was done


@dataclass(frozen=True)
class Result:
    stage: str
    variant: str
    media_s: float
    cold_s: float | None = None
    warm_s: list[float] = field(default_factory=list)
    error: str | None = None
    note: str = ""

    @property
    def median_s(self) -> float | None:
        return statistics.median(self.warm_s) if self.warm_s else None


def measure(case: Case, warm: int = WARM_RUNS, clock: Callable[[], float] = time.perf_counter) -> Result:
    """One cold run, then ``warm`` more. A variant this PC cannot run is recorded, not fatal."""
    times: list[float] = []
    note = None
    try:
        for _ in range(1 + warm):
            start = clock()
            note = case.work()
            times.append(clock() - start)
    except Exception as exc:  # a missing GPU, codec or library shows up in many ways
        reason = f"{type(exc).__name__}: {exc}"
        return Result(case.stage, case.variant, case.media_s, error=reason)
    return Result(case.stage, case.variant, case.media_s, times[0], times[1:], note=note or "")


def measure_all(cases: Sequence[Case], progress: Callable[[Case], None]) -> list[Result]:
    """One at a time: two at once would compete for the same CPU and GPU."""
    results = []
    for case in cases:
        progress(case)
        results.append(measure(case))
    return results
