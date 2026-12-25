"""The evaluation harness and report generator, on synthetic signals and ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vodcut.config import ScoringConfig
from vodcut.core import SignalSeries
from vodcut.eval.ground_truth import Clip
from vodcut.eval.harness import MIN_USABLE_CLIPS, evaluate_vod, temporary_components
from vodcut.eval.report import (
    BEGIN_MARKER,
    END_MARKER,
    append_to_eval_md,
    config_hash,
    render_run,
    run_record,
    write_run,
)

HOUR = 3600
CFG = ScoringConfig(weights={"audio_rms": 1.0, "chat_rate": 1.0})
SPIKES = [300, 900, 1500, 2100, 2700, 3300]


def signal(name: str, spikes: list[int], height: float = 6.0) -> SignalSeries:
    values = np.zeros(HOUR)
    values[spikes] = height
    return SignalSeries(name, 1.0, values)


def clips_at(times: list[int], per_moment: int = 4) -> list[Clip]:
    """`per_moment` overlapping 30 s clips around each time."""
    return [Clip(f"c{t}_{i}", t - 15 + 2 * i, 30.0, view_count=10) for t in times for i in range(per_moment)]


def run() -> object:
    signals = [signal("audio_rms", SPIKES), signal("chat_rate", SPIKES[:2])]
    return evaluate_vod("111", signals, clips_at(SPIKES), float(HOUR), CFG, dropped={"no_offset": 3})


def test_k_scales_with_vod_length_and_clips_merge_into_moments() -> None:
    result = evaluate_vod(
        "111", [signal("audio_rms", SPIKES)], clips_at(SPIKES), float(HOUR), CFG, dropped={}
    )
    assert result.k == 5  # 5 per hour
    assert result.usable_clips == 24
    assert result.moments == 6
    assert result.eligible is True


def test_methods_are_fusion_then_each_signal_alone_then_random() -> None:
    result = evaluate_vod(
        "111",
        [signal("audio_rms", SPIKES), signal("chat_rate", SPIKES[:2])],
        clips_at(SPIKES),
        float(HOUR),
        CFG,
        dropped={},
    )
    assert [m.method for m in result.methods] == ["fusion", "audio_rms only", "chat_rate only"]
    assert result.random.trials == 1000


def test_a_signal_that_points_at_every_moment_scores_perfectly() -> None:
    result = evaluate_vod(
        "111", [signal("audio_rms", SPIKES)], clips_at(SPIKES), float(HOUR), CFG, dropped={}
    )
    audio = next(m for m in result.methods if m.method == "audio_rms only")
    assert audio.predictions == 5
    assert audio.precision == 1.0
    assert audio.recall == pytest.approx(5 / 6)  # k = 5 clips cannot find 6 moments


def test_a_signal_that_points_nowhere_useful_scores_zero() -> None:
    wrong = [s + 150 for s in SPIKES]
    result = evaluate_vod("111", [signal("audio_rms", wrong)], clips_at(SPIKES), float(HOUR), CFG, dropped={})
    audio = next(m for m in result.methods if m.method == "audio_rms only")
    assert audio.precision == 0.0
    assert audio.recall == 0.0


def test_a_method_returning_fewer_than_k_clips_is_reported_not_hidden() -> None:
    """Two chat spikes give two clips for k = 5: the three missing ones count as wrong."""
    result = evaluate_vod(
        "111",
        [signal("audio_rms", SPIKES), signal("chat_rate", SPIKES[:2])],
        clips_at(SPIKES),
        float(HOUR),
        CFG,
        dropped={},
    )
    chat = next(m for m in result.methods if m.method == "chat_rate only")
    assert chat.predictions == 2
    assert chat.recall == pytest.approx(2 / 6)
    assert chat.precision == pytest.approx(2 / 5)


def test_random_baseline_is_far_below_a_working_method() -> None:
    result = evaluate_vod(
        "111", [signal("audio_rms", SPIKES)], clips_at(SPIKES), float(HOUR), CFG, dropped={}
    )
    assert result.random.precision_mean < 0.2  # ~6 x 60 s of targets in an hour
    assert result.random.precision_hi < 1.0


def test_vod_with_too_few_clips_is_marked_ineligible() -> None:
    few = clips_at(SPIKES[:2], per_moment=2)
    result = evaluate_vod("111", [signal("audio_rms", SPIKES)], few, float(HOUR), CFG, dropped={})
    assert result.usable_clips == 4
    assert result.usable_clips < MIN_USABLE_CLIPS
    assert result.eligible is False


def test_no_usable_clips_is_an_error() -> None:
    with pytest.raises(ValueError, match="no usable clips"):
        evaluate_vod("111", [signal("audio_rms", SPIKES)], [], float(HOUR), CFG, dropped={})


def test_eval_always_uses_the_configured_weights_for_fusion() -> None:
    """Fusion must use cfg.weights, including a zero weight, not silently reweight."""
    cfg = CFG.model_copy(update={"weights": {"audio_rms": 1.0, "chat_rate": 0.0}})
    wrong = [s + 150 for s in SPIKES]
    result = evaluate_vod(
        "111",
        [signal("audio_rms", SPIKES), signal("chat_rate", wrong, height=8.0)],
        clips_at(SPIKES),
        float(HOUR),
        cfg,
        dropped={},
    )
    fusion = next(m for m in result.methods if m.method == "fusion")
    assert fusion.precision == 1.0
    assert [m.method for m in result.methods] == ["fusion", "audio_rms only"]


# --- provenance and report ------------------------------------------------------------


def test_temporary_components_are_detected() -> None:
    """While Dan's tasks are stand-ins, every result must say so."""
    found = temporary_components()
    assert set(found) <= {"chat_rate scorer", "nms"}


def test_config_hash_is_stable_and_sensitive() -> None:
    assert config_hash(CFG) == config_hash(CFG.model_copy())
    assert config_hash(CFG) != config_hash(CFG.model_copy(update={"chat_lag_s": 10.0}))
    assert len(config_hash(CFG)) == 12


def record() -> dict[str, object]:
    return run_record(
        [run()],  # type: ignore[list-item]
        CFG,
        git_sha="abc1234",
        git_dirty=False,
        timestamp="2026-11-16T20:00:00Z",
        label="unit test",
    )


def test_run_record_carries_provenance() -> None:
    data = record()
    assert data["git_sha"] == "abc1234"
    assert data["git_dirty"] is False
    assert data["config_hash"] == config_hash(CFG)
    assert data["label"] == "unit test"
    assert isinstance(data["temporary_components"], list)
    vods = data["vods"]
    assert isinstance(vods, list)
    assert vods[0]["video_id"] == "111"
    assert vods[0]["dropped"] == {"no_offset": 3}


def test_run_record_round_trips_through_json(tmp_path: Path) -> None:
    path = write_run(record(), tmp_path)
    assert path.parent == tmp_path
    assert json.loads(path.read_text(encoding="utf-8"))["git_sha"] == "abc1234"


def test_rendered_report_shows_every_method_and_the_provenance() -> None:
    text = render_run(record())
    assert "abc1234" in text
    assert config_hash(CFG) in text
    assert "unit test" in text
    for row in ("fusion", "audio_rms only", "chat_rate only", "random"):
        assert f"| {row} |" in text
    assert "| 111 |" not in text  # the VOD is a heading, not a table row
    assert "111" in text
    assert "k = 5" in text


def test_rendered_report_flags_a_dirty_tree_and_ineligible_vods() -> None:
    few = clips_at(SPIKES[:2], per_moment=2)
    result = evaluate_vod("222", [signal("audio_rms", SPIKES)], few, float(HOUR), CFG, dropped={})
    data = run_record([result], CFG, git_sha="abc1234", git_dirty=True, timestamp="t", label="x")
    text = render_run(data)
    assert "uncommitted changes" in text
    assert "NOT ELIGIBLE" in text


def test_append_to_eval_md_inserts_before_the_end_marker_and_keeps_history(tmp_path: Path) -> None:
    path = tmp_path / "EVAL.md"
    path.write_text(f"# Rules\n\n{BEGIN_MARKER}\n{END_MARKER}\n\ntail\n", encoding="utf-8")
    append_to_eval_md(path, "FIRST RUN")
    append_to_eval_md(path, "SECOND RUN")
    text = path.read_text(encoding="utf-8")
    assert (
        text.index(BEGIN_MARKER) < text.index("FIRST RUN") < text.index("SECOND RUN") < text.index(END_MARKER)
    )
    assert text.startswith("# Rules")
    assert text.rstrip().endswith("tail")


def test_append_to_eval_md_without_markers_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "EVAL.md"
    path.write_text("# no markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="marker"):
        append_to_eval_md(path, "X")


def test_random_windows_have_the_same_length_as_the_methods_clips() -> None:
    """window_s is rounded to whole bins for the methods, so it must be for random too."""
    cfg = CFG.model_copy(update={"window_s": 30.4})
    result = evaluate_vod(
        "111", [signal("audio_rms", SPIKES)], clips_at(SPIKES), float(HOUR), cfg, dropped={}
    )
    assert result.window_s == 30.0


def test_report_says_how_much_of_the_vod_viewers_clipped() -> None:
    result = evaluate_vod(
        "111", [signal("audio_rms", SPIKES)], clips_at(SPIKES), float(HOUR), CFG, dropped={}
    )
    assert result.covered_frac == pytest.approx(6 * 36 / HOUR)  # 4 clips of 30 s, 2 s apart
    assert result.longest_moment_s == 36.0
