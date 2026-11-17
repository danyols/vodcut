"""End to end on the synthetic fixture, through real ffmpeg.

The fixture has one planted highlight at 18-20 s (see tests/fixtures/make_fixture.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.config import ScoringConfig
from vodcut.ingest import media
from vodcut.ingest.chat import load_chat
from vodcut.ingest.media import MediaError
from vodcut.pipeline import score_vod

pytestmark = pytest.mark.integration

HIGHLIGHT_START_S, HIGHLIGHT_END_S = 18.0, 20.0


def test_probe_duration(fixture_video: Path) -> None:
    assert media.probe_duration(fixture_video) == pytest.approx(30.0, abs=0.2)


def test_audio_is_loud_exactly_where_planted(fixture_video: Path) -> None:
    db = media.decode_audio_db(fixture_video, hop_s=1.0)
    assert len(db) in (30, 31)  # the encoded audio track may run a few ms past 30 s
    loud, quiet = db[18:20], np.concatenate([db[2:17], db[21:29]])
    assert loud.min() - quiet.max() > 20.0  # 5% -> 100% volume is 26 dB


def test_scene_cuts_are_found_where_planted(fixture_video: Path) -> None:
    frames = media.scene_frames(fixture_video, fps=2.0)
    assert 58 <= len(frames) <= 62  # 30 s at 2 fps
    cut_times = [time_s for time_s, score in frames if score >= 0.3]
    assert len(cut_times) == 4  # the picture flips at 17.0, 18.2, 19.4 and 20.6
    assert all(16.5 <= time_s <= 21.0 for time_s in cut_times)


def test_not_a_media_file_is_a_clear_error(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.mp4"
    bogus.write_text("this is not a video")
    with pytest.raises(MediaError, match="ffprobe failed"):
        media.probe_duration(bogus)
    with pytest.raises(MediaError, match="decoding audio"):
        media.decode_audio_db(bogus, hop_s=1.0)


def test_top_clip_contains_the_planted_highlight(
    fixture_video: Path, fixture_chat: Path, fixture_config: ScoringConfig
) -> None:
    result = score_vod(fixture_video, load_chat(fixture_chat), fixture_config)
    assert [s.name for s in result.signals] == ["audio_rms", "chat_rate", "keyword_burst", "scene_change"]
    assert len(result.windows) == 1  # 5 clips per hour, rounded up, for a 30 s video
    top = result.windows[0]
    assert top.start_s <= HIGHLIGHT_START_S
    assert top.end_s >= HIGHLIGHT_END_S
    assert top.duration_s == 6.0


@pytest.mark.parametrize("signal", ["audio_rms", "chat_rate", "keyword_burst", "scene_change"])
def test_each_signal_alone_finds_the_highlight(
    signal: str, fixture_video: Path, fixture_chat: Path, fixture_config: ScoringConfig
) -> None:
    """The ablation mechanism: one weight on, the rest off."""
    cfg = fixture_config.model_copy(update={"weights": {signal: 1.0}})
    result = score_vod(fixture_video, load_chat(fixture_chat), cfg)
    assert [s.name for s in result.signals] == [signal]
    top = result.windows[0]
    assert top.start_s < HIGHLIGHT_END_S
    assert top.end_s > HIGHLIGHT_START_S


def test_scoring_without_chat_uses_the_video_signals_only(
    fixture_video: Path, fixture_config: ScoringConfig
) -> None:
    result = score_vod(fixture_video, None, fixture_config)
    assert [s.name for s in result.signals] == ["audio_rms", "scene_change"]
    assert result.windows[0].start_s <= HIGHLIGHT_START_S < result.windows[0].end_s


def test_stage_timings_are_recorded(
    fixture_video: Path, fixture_chat: Path, fixture_config: ScoringConfig
) -> None:
    result = score_vod(fixture_video, load_chat(fixture_chat), fixture_config)
    assert [t.name for t in result.timings] == ["probe", "decode_audio", "decode_scene", "scoring", "fusion"]
    assert all(t.ok and t.seconds >= 0 for t in result.timings)


def test_disabled_signal_skips_its_decode(fixture_video: Path, fixture_config: ScoringConfig) -> None:
    cfg = fixture_config.model_copy(update={"weights": {"audio_rms": 1.0}})
    result = score_vod(fixture_video, None, cfg)
    assert "decode_scene" not in [t.name for t in result.timings]


def test_cli_score_prints_json(fixture_video: Path, fixture_chat: Path) -> None:
    config = fixture_video.parent / "fixture.toml"
    result = CliRunner().invoke(
        cli.app, ["score", str(fixture_video), "--chat", str(fixture_chat), "--config", str(config)]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["duration_s"] == pytest.approx(30.0, abs=0.2)
    assert payload["signals"] == ["audio_rms", "chat_rate", "keyword_burst", "scene_change"]
    assert len(payload["clips"]) == 1
    clip = payload["clips"][0]
    assert clip["rank"] == 1
    assert clip["start_s"] <= HIGHLIGHT_START_S
    assert clip["end_s"] >= HIGHLIGHT_END_S
    assert {t["stage"] for t in payload["timings"]} >= {"probe", "decode_audio", "scoring", "fusion"}


def test_cli_score_reports_a_missing_file_without_a_traceback(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.app, ["score", str(tmp_path / "nope.mp4")])
    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert "Traceback" not in result.output
