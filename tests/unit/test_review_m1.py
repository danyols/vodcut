"""Regression tests for the M1 review findings. Each pins a case the first version got wrong."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from vodcut.config import DEFAULT_WEIGHTS, ScoringConfig, load_scoring_config
from vodcut.core import SignalSeries
from vodcut.fusion.fuse import rank_windows
from vodcut.fusion.nms import nms
from vodcut.ingest import media
from vodcut.ingest.chat import ChatMessage, load_chat
from vodcut.ingest.media import MediaError, MediaInfo
from vodcut.pipeline import active_scorers, check_weights
from vodcut.scorers.audio_rms import SILENCE_DBFS, audio_rms_series
from vodcut.scorers.normalize import rolling_robust_z
from vodcut.scorers.registry import DEFAULT_SCORERS
from vodcut.scorers.scene_change import scene_change_series

CFG = ScoringConfig(baseline_window_s=20.0, min_baseline_s=5.0, chat_lag_s=0.0)


# --- scene: series length and centring ------------------------------------------------


@pytest.mark.parametrize("duration_s", [1.0, 5.0, 9.0, 10.0, 11.0])
def test_scene_series_has_one_value_per_bin_even_for_very_short_videos(duration_s: float) -> None:
    """np.convolve(mode="same") returns the LONGER input's length; a 5 s video got 10 bins."""
    series = scene_change_series([(0.5, 0.9)], duration_s=duration_s, cfg=CFG)
    assert len(series.values) == int(duration_s)


def test_scene_cut_rate_window_is_centred() -> None:
    cfg = CFG.model_copy(update={"scene_rate_window_s": 3.0, "min_baseline_s": 1.0})
    series = scene_change_series([(30.5, 0.9)], duration_s=60.0, cfg=cfg)
    # One cut in bin 30, counted by the 3-bin windows centred on 29, 30 and 31. Bin 29 sees
    # it first, against an all-zero past. Bins 30 and 31 are then compared with a past
    # that already contains the earlier windows.
    assert series.values[28] == 0.0
    assert series.values[29] == 1.0
    assert series.values[32] <= 0.0


# --- config ---------------------------------------------------------------------------


def test_scoring_that_is_not_a_table_is_a_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("scoring = 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="table"):
        load_scoring_config(path)


@pytest.mark.parametrize("field", ["window_s", "z_max", "baseline_window_s", "hop_s"])
def test_infinite_and_nan_settings_are_rejected(field: str) -> None:
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            ScoringConfig(**{field: bad})


def test_infinite_weight_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(weights={"audio_rms": float("inf")})


def test_unknown_weight_name_is_an_error_that_lists_the_valid_names() -> None:
    """A typo used to be ignored silently, switching that signal off."""
    cfg = ScoringConfig(weights={"audo_rms": 1.0})
    with pytest.raises(ValueError, match="audo_rms") as excinfo:
        check_weights(DEFAULT_SCORERS, cfg)
    assert "audio_rms" in str(excinfo.value)


def test_known_weight_names_pass() -> None:
    check_weights(DEFAULT_SCORERS, ScoringConfig())


# --- inputs that do not exist ---------------------------------------------------------


def test_scorers_are_dropped_when_their_input_does_not_exist() -> None:
    names = [
        s.name
        for s in active_scorers(
            DEFAULT_SCORERS,
            ScoringConfig(weights={**DEFAULT_WEIGHTS, "scene_change": 0.5}),
            available=frozenset({"scene", "chat"}),
        )
    ]
    assert names == ["chat_rate", "keyword_burst", "scene_change"]  # no audio track


def test_parse_probe_reads_duration_and_stream_types() -> None:
    text = '{"streams": [{"codec_type": "video"}, {"codec_type": "audio"}], "format": {"duration": "30.0"}}'
    assert media.parse_probe(text) == MediaInfo(duration_s=30.0, has_audio=True, has_video=True)


def test_parse_probe_video_only_and_audio_only() -> None:
    video_only = '{"streams": [{"codec_type": "video"}], "format": {"duration": "5"}}'
    audio_only = '{"streams": [{"codec_type": "audio"}], "format": {"duration": "5"}}'
    assert media.parse_probe(video_only) == MediaInfo(5.0, has_audio=False, has_video=True)
    assert media.parse_probe(audio_only) == MediaInfo(5.0, has_audio=True, has_video=False)


def test_parse_probe_without_streams_key() -> None:
    assert media.parse_probe('{"format": {"duration": "5"}}') == MediaInfo(5.0, False, False)


def test_parse_probe_rejects_garbage() -> None:
    with pytest.raises(MediaError, match="duration"):
        media.parse_probe("not json")


# --- audio: silence must not poison the baseline --------------------------------------


def test_speech_after_a_muted_stretch_is_not_a_highlight() -> None:
    """Twitch mutes copyrighted audio; "starting soon" screens are silent.

    While most of the baseline is digital silence, its median is the -100 dB floor and its
    MAD is 0, so ordinary audio coming back scored z ~ 70 and took every clip.
    """
    cfg = ScoringConfig()  # the real 300 s baseline
    db = np.full(900, -30.0)
    db[300:480] = SILENCE_DBFS
    z = audio_rms_series(db, cfg).values
    assert z[480:].max() < 1.0


def test_a_real_spike_is_still_found_after_the_baseline_recovers() -> None:
    cfg = ScoringConfig()
    db = np.full(1200, -30.0)
    db[300:480] = SILENCE_DBFS
    db[1000] = -10.0
    z = audio_rms_series(db, cfg).values
    assert int(np.argmax(z)) == 1000
    assert z[1000] == pytest.approx(20.0)


def test_a_vod_that_starts_silent_does_not_score_the_first_sound() -> None:
    cfg = ScoringConfig()
    db = np.concatenate([np.full(200, SILENCE_DBFS), np.full(600, -30.0)])
    assert audio_rms_series(db, cfg).values.max() < 1.0


# --- fusion edges ---------------------------------------------------------------------


def test_a_clip_never_ends_after_the_vod() -> None:
    """A 40.4 s VOD has 41 bins (the last is partial); the last window must stop at 40.4."""
    cfg = ScoringConfig(window_s=6.0, weights={"audio_rms": 1.0})
    values = np.zeros(41)
    values[39] = 6.0
    ranked = rank_windows([SignalSeries("audio_rms", 1.0, values)], cfg, top_k=1, duration_s=40.4)
    assert ranked[0].end_s <= 40.4


def test_nms_with_max_keep_zero_returns_nothing() -> None:
    from vodcut.core import Window

    assert nms([Window(0, 30, 1.0)], iou_threshold=0.3, max_keep=0) == []


# --- normalize: wide windows ----------------------------------------------------------


def test_wide_windows_match_the_reference_definition() -> None:
    """Rows past the NaN padding take a faster path; it must give identical numbers."""
    rng = np.random.default_rng(3)
    values = rng.normal(size=2000)
    got = rolling_robust_z(values, window=700, min_scale=0.5, min_periods=5, block_rows=256)
    for i in (5, 699, 700, 701, 1500, 1999):
        past = values[max(0, i - 700) : i]
        median = np.median(past)
        scale = max(1.4826 * np.median(np.abs(past - median)), 0.5)
        assert got[i] == pytest.approx((values[i] - median) / scale, abs=1e-12)


# --- media parsing --------------------------------------------------------------------


def test_scene_parser_handles_scientific_notation_and_negative_times() -> None:
    text = (
        "frame:0 pts:0 pts_time:1e-05\nlavfi.scene_score=0.100000\n"
        "frame:1 pts:1 pts_time:-0.5\nlavfi.scene_score=0.200000\n"
        "frame:2 pts:2 pts_time:1.2.3\nlavfi.scene_score=0.300000\n"
        "frame:3 pts:3 pts_time:2.5\nlavfi.scene_score=0.400000\n"
    )
    assert media.parse_scene_output(text) == [(1e-05, 0.1), (-0.5, 0.2), (2.5, 0.4)]


def test_missing_ffprobe_is_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "x.mp4"
    video.write_bytes(b"0")

    def no_such_program(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr("vodcut.ingest.media.subprocess.run", no_such_program)
    with pytest.raises(MediaError, match="not on PATH"):
        media.probe(video)


def test_missing_ffmpeg_is_a_clear_error_when_decoding_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "x.mp4"
    video.write_bytes(b"0")

    def no_such_program(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr("vodcut.ingest.media.subprocess.Popen", no_such_program)
    with pytest.raises(MediaError, match="not on PATH"):
        media.decode_audio_db(video, hop_s=1.0)


# --- chat -----------------------------------------------------------------------------


def test_chat_file_with_a_utf8_bom_loads(tmp_path: Path) -> None:
    """Windows tools often write a byte-order mark; json refuses it under plain utf-8."""
    path = tmp_path / "chat.json"
    path.write_bytes(b"\xef\xbb\xbf" + b'[{"t": 1, "user": "a", "text": "hi"}]')
    assert load_chat(path) == [ChatMessage(1.0, "a", "hi")]
