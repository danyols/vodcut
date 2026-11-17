from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from vodcut.config import ScoringConfig, load_scoring_config


def test_defaults_are_valid() -> None:
    cfg = ScoringConfig()
    assert cfg.hop_s == 1.0
    assert cfg.baseline_bins == 300
    assert cfg.min_baseline_bins == 30
    assert cfg.window_bins == 30


def test_bin_counts_follow_hop() -> None:
    cfg = ScoringConfig(hop_s=0.5, baseline_window_s=60.0, min_baseline_s=10.0, window_s=20.0)
    assert (cfg.baseline_bins, cfg.min_baseline_bins, cfg.window_bins) == (120, 20, 40)


@pytest.mark.parametrize(
    "overrides",
    [
        {"hop_s": 0.0},
        {"z_max": -1.0},
        {"chat_lag_s": -5.0},
        {"peak_position": 1.0},
        {"nms_iou": 1.5},
        {"min_baseline_s": 400.0},  # longer than the baseline window
        {"weights": {"audio_rms": -1.0}},
        {"unknown_option": 1},
    ],
)
def test_invalid_values_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(**overrides)


def test_load_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "vodcut.toml"
    path.write_text("[scoring]\nchat_lag_s = 18.0\n\n[scoring.weights]\naudio_rms = 2.0\n", encoding="utf-8")
    cfg = load_scoring_config(path)
    assert cfg.chat_lag_s == 18.0
    assert cfg.weights == {"audio_rms": 2.0}


def test_load_without_a_file_gives_defaults() -> None:
    assert load_scoring_config(None) == ScoringConfig()


def test_load_file_without_scoring_table_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "vodcut.toml"
    path.write_text("[other]\nx = 1\n", encoding="utf-8")
    assert load_scoring_config(path) == ScoringConfig()
