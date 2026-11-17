from __future__ import annotations

import json
import logging

import pytest

from vodcut.timing import StageTiming, stage


class FakeClock:
    """A clock the test advances by hand, so durations are exact."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_stage_records_elapsed_seconds() -> None:
    clock = FakeClock()
    with stage("decode", clock=clock) as timing:
        clock.now += 2.5
    assert timing.seconds == pytest.approx(2.5)
    assert timing.ok is True
    assert timing.name == "decode"


def test_stage_appends_to_sink() -> None:
    clock = FakeClock()
    sink: list[StageTiming] = []
    with stage("asr", sink=sink, clock=clock):
        clock.now += 1.0
    with stage("encode", sink=sink, clock=clock):
        clock.now += 3.0
    assert [(t.name, t.seconds) for t in sink] == [("asr", 1.0), ("encode", 3.0)]


def test_stage_records_failure_and_reraises() -> None:
    clock = FakeClock()
    sink: list[StageTiming] = []

    def work() -> None:
        with stage("encode", sink=sink, clock=clock):
            clock.now += 0.5
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        work()
    assert sink[0].ok is False
    assert sink[0].seconds == pytest.approx(0.5)
    assert sink[0].error == "ValueError: boom"


def test_stage_emits_one_structured_log_line(caplog: pytest.LogCaptureFixture) -> None:
    clock = FakeClock()
    with caplog.at_level(logging.INFO, logger="vodcut.timing"), stage("score", job_id="j1", clock=clock):
        clock.now += 0.25
    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].getMessage())
    assert payload == {"event": "stage", "stage": "score", "job_id": "j1", "seconds": 0.25, "ok": True}


def test_failed_stage_log_includes_error(caplog: pytest.LogCaptureFixture) -> None:
    with (
        caplog.at_level(logging.INFO, logger="vodcut.timing"),
        pytest.raises(RuntimeError),
        stage("render", clock=FakeClock()),
    ):
        raise RuntimeError("nvenc died")
    payload = json.loads(caplog.records[0].getMessage())
    assert payload["ok"] is False
    assert payload["error"] == "RuntimeError: nvenc died"


def test_log_omits_job_id_when_not_given(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="vodcut.timing"), stage("score", clock=FakeClock()):
        pass
    assert "job_id" not in json.loads(caplog.records[0].getMessage())


def test_failed_stage_logs_exactly_once_without_a_sink(caplog: pytest.LogCaptureFixture) -> None:
    def work() -> None:
        with stage("render", clock=FakeClock()):
            raise RuntimeError("x")

    with caplog.at_level(logging.INFO, logger="vodcut.timing"), pytest.raises(RuntimeError):
        work()
    assert len(caplog.records) == 1


def test_interrupt_is_recorded_and_reraised() -> None:
    """Ctrl+C is a BaseException, not an Exception; the stage must still be timed."""
    sink: list[StageTiming] = []

    def work() -> None:
        with stage("encode", sink=sink, clock=FakeClock()):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        work()
    assert sink[0].ok is False
    assert sink[0].error == "KeyboardInterrupt: "
