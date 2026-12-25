"""ASR fallback, encoder choice, render settings and clip selection. No GPU, no ffmpeg."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from vodcut import cli
from vodcut.config import RenderConfig, load_render_config
from vodcut.core import Window
from vodcut.ingest import media
from vodcut.render.asr import AsrError, Transcriber, join_pieces, load_transcriber, move_early_words
from vodcut.render.captions import Word
from vodcut.render.render import (
    add_names,
    choose_encoder,
    clip_name,
    parse_box,
    parse_span,
    pick_visible,
    vod_id_of,
    words_in_clip,
)


class FakeModel:
    """Like faster-whisper: transcribe() is lazy, so a broken GPU only fails on iteration."""

    def __init__(self, fail: bool = False, fail_after: int = 10**6) -> None:
        self.fail = fail
        self.fail_after = fail_after  # calls that work before it breaks
        self.options: dict[str, Any] = {}

    def transcribe(self, audio: Any, **options: Any) -> tuple[Any, None]:
        self.options = options
        self.fail_after -= 1
        broken = self.fail or self.fail_after < 0

        def segments() -> Any:
            if broken:
                raise RuntimeError("cudnn_ops64_9.dll not found")
            yield SimpleNamespace(words=[SimpleNamespace(start=0.5, end=0.9, word=" hey")])
            yield SimpleNamespace(words=None)

        return segments(), None


def test_words_come_from_every_segment() -> None:
    model = FakeModel()
    transcriber = Transcriber(lambda device: model, "cpu", language=None, hotwords="lowkey")
    assert transcriber(np.zeros(16000, dtype=np.float32)) == [Word(0.5, 0.9, " hey")]
    assert model.options["word_timestamps"] is True  # without it there are no captions at all
    assert model.options["vad_filter"] is True
    assert model.options["hotwords"] == "lowkey"


def test_a_gpu_that_fails_during_a_real_clip_is_replaced_by_the_cpu(caplog: pytest.LogCaptureFixture) -> None:
    made: list[str] = []

    def make(name: str, device: str) -> FakeModel:
        made.append(device)
        return FakeModel(fail_after=1 if device == "cuda" else 99)  # only the start-up check passes

    transcriber = load_transcriber("small", None, "", make)
    assert transcriber(np.zeros(16000, dtype=np.float32)) == [Word(0.5, 0.9, " hey")]
    assert transcriber.device == "cpu"
    transcriber(np.zeros(16000, dtype=np.float32))
    assert made == ["cuda", "cpu"]  # and it stays there
    assert "falls back" in caplog.text


def test_speech_recognition_that_fails_everywhere_is_one_clear_error() -> None:
    transcriber = load_transcriber(
        "small", None, "", lambda name, device: FakeModel(fail_after=1 if device == "cuda" else 0)
    )
    with pytest.raises(AsrError, match="cudnn"):
        transcriber(np.zeros(16000, dtype=np.float32))


def test_gpu_is_used_when_a_real_inference_works() -> None:
    asked: list[str] = []

    def make(name: str, device: str) -> FakeModel:
        asked.append(device)
        return FakeModel()

    assert load_transcriber("small", None, "", make).device == "cuda"
    assert asked == ["cuda"]


def test_a_gpu_that_loads_but_cannot_run_falls_back_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    transcriber = load_transcriber("small", None, "", lambda name, device: FakeModel(fail=device == "cuda"))
    assert transcriber.device == "cpu"
    assert "cudnn_ops64_9.dll" in caplog.text


def test_encoder_is_nvenc_only_if_a_test_encode_works(caplog: pytest.LogCaptureFixture) -> None:
    assert choose_encoder("auto", lambda: None) == "h264_nvenc"
    assert choose_encoder("auto", lambda: "driver too old") == "libx264"
    assert "driver too old" in caplog.text
    assert choose_encoder("libx264", lambda: pytest.fail("must not probe")) == "libx264"


def test_words_are_clamped_to_the_clip() -> None:
    spoken = [Word(-0.1, 0.4, "a"), Word(2.8, 3.4, "b"), Word(3.2, 3.5, "c"), Word(-2.0, -1.0, "d")]
    assert words_in_clip(spoken, 3.0) == [Word(0.0, 0.4, "a"), Word(2.8, 3.0, "b")]


def test_words_without_a_length_are_kept() -> None:
    """Whisper gives some real words the same start and end. They were spoken all the same."""
    assert words_in_clip([Word(1.0, 1.0, "have")], 3.0) == [Word(1.0, 1.0, "have")]


@pytest.mark.parametrize(
    ("text", "span"),
    [("90-120", (90.0, 120.0)), ("1:30-2:00", (90.0, 120.0)), ("1:00:00-1:00:20.5", (3600.0, 3620.5))],
)
def test_parse_span(text: str, span: tuple[float, float]) -> None:
    assert parse_span(text) == span


@pytest.mark.parametrize("text", ["", "90", "120-90", "a-b", "-5-10", "1:2:3:4-9", "nan-5"])
def test_parse_span_rejects_nonsense(text: str) -> None:
    with pytest.raises(ValueError, match="span"):
        parse_span(text)


def test_clip_names_sort_by_rank_and_show_the_time() -> None:
    assert clip_name(3, 3725.4) == "clip_03_1h02m05s.mp4"


def test_clip_audio_command_seeks_first() -> None:
    args = media.clip_audio_command(Path("v.mp4"), 10.0, 40.0, 16000)
    assert args.index("-ss") < args.index("-i")
    assert args[args.index("-t") + 1] == "30.000"


def test_render_config_comes_from_its_own_table(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("[render]\nfacecam = [0.0, 0.1, 0.25, 0.25]\nmax_words = 2\n", encoding="utf-8")
    cfg = load_render_config(path)
    assert cfg.facecam == (0.0, 0.1, 0.25, 0.25)
    assert cfg.max_words == 2
    assert load_render_config(None) == RenderConfig()
    with pytest.raises(ValueError, match="frame"):
        RenderConfig(facecam=(0.9, 0.0, 0.5, 0.5))
    with pytest.raises(ValueError, match="too small"):
        RenderConfig(facecam=(0.0, 0.0, 0.002, 0.002))


@pytest.mark.parametrize("text", ["0,0,0.3", "a,b,c,d", ""])
def test_facecam_needs_four_numbers(text: str) -> None:
    with pytest.raises(ValueError, match="four"):
        parse_box(text)


def test_full_quality_needs_a_vod_folder() -> None:
    assert vod_id_of(Path("data/vods/123/video.mp4")) == "123"
    with pytest.raises(ValueError, match="--hq"):
        vod_id_of(Path("holiday.mp4"))


def test_signed_urls_never_reach_an_error_message() -> None:
    message = media.hide_urls("Error opening https://x.example/a.m3u8?token=s3cret: 403")
    assert message == "Error opening <url>: 403"


def test_render_command_reports_a_missing_video_in_one_line(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.app, ["render", str(tmp_path / "no.mp4"), "--at", "0-5"])
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "Traceback" not in result.output


def test_frame_command_draws_a_ruler_in_tenths() -> None:
    args = media.frame_command(Path("v.mp4"), 90.0, Path("f.png"))
    assert args.index("-ss") < args.index("-i")
    assert "drawgrid=w=iw/10:h=ih/10" in args[args.index("-vf") + 1]


def test_dark_clips_are_replaced_by_the_next_best() -> None:
    windows = [Window(0, 30, 5.0), Window(100, 130, 4.0), Window(200, 230, 3.0), Window(300, 330, 2.0)]
    dark = {0: 0.0, 100: 0.7, 200: 0.5, 300: 0.0}
    looked_at: list[float] = []

    def dark_of(window: Window) -> float:
        looked_at.append(window.start_s)
        return dark[int(window.start_s)]

    kept, skipped = pick_visible(windows, dark_of, count=2, max_dark_frac=0.5)
    assert kept == [windows[0], windows[2]]  # exactly the limit is still allowed
    assert skipped == [windows[1]]
    assert looked_at == [0, 100, 200]  # stops once it has enough


def test_when_too_many_are_dark_fewer_clips_come_back() -> None:
    windows = [Window(0, 30, 5.0), Window(100, 130, 4.0)]
    assert pick_visible(windows, lambda w: 1.0, count=2, max_dark_frac=0.5) == ([], windows)


def test_names_are_added_to_the_expected_words() -> None:
    assert add_names("lowkey, bro", "Marlon, Jason") == "lowkey, bro, Marlon, Jason"
    assert add_names("", "Marlon") == "Marlon"
    assert add_names("lowkey", " ") == "lowkey"


def timed(*words: tuple[float, float, str]) -> list[Word]:
    return [Word(*word) for word in words]


def test_a_word_placed_on_noise_before_a_pause_is_moved() -> None:
    """Times from a real clip: "Next" was shown at 2.5 s and said at 6.0 s."""
    words = timed((2.51, 4.15, " Next,"), (7.69, 7.97, " at"), (7.97, 8.45, " center,"))
    uncut = timed((5.96, 6.72, " Next"), (7.68, 7.98, " at"), (7.98, 8.46, " center"))
    assert move_early_words(words, uncut) == [Word(5.96, 6.72, " Next,"), *words[1:]]


def test_all_the_words_before_the_pause_that_belong_after_it_are_moved() -> None:
    words = timed((0.5, 0.8, "right"), (0.8, 1.0, "so"), (1.0, 1.2, "you"), (4.0, 4.3, "know"))
    uncut = timed((0.5, 0.8, "right"), (3.4, 3.6, "so"), (3.6, 4.0, "you"), (4.0, 4.3, "know"))
    assert [w.start_s for w in move_early_words(words, uncut)] == [0.5, 3.4, 3.6, 4.0]


def test_words_away_from_a_pause_keep_their_times() -> None:
    """The second pass disagrees about "c" by more than MOVED_S, but no long gap follows it."""
    words = timed((0.0, 0.3, "a"), (0.3, 0.6, "b"), (5.0, 5.3, "c"), (6.0, 6.3, "d"))
    uncut = timed((0.0, 0.3, "a"), (0.4, 0.6, "b"), (5.6, 5.9, "c"), (6.0, 6.3, "d"))
    assert move_early_words(words, uncut) == words


def test_a_word_said_on_both_sides_of_a_pause_stays_where_it_was() -> None:
    words = timed((1.0, 1.4, "no"), (5.0, 5.4, "no"))
    assert move_early_words(words, timed((5.0, 5.4, "no"))) == words
    assert move_early_words(words, timed((4.9, 5.4, "no"))) == words


def test_a_moved_word_never_comes_after_or_overlaps_the_next_one() -> None:
    words = timed((1.0, 1.4, "so"), (5.0, 5.4, "you"))
    assert move_early_words(words, timed((6.0, 6.3, "so"), (6.3, 6.6, "you"))) == words
    slightly_over = timed((4.6, 5.1, "so"), (5.1, 5.4, "you"))
    assert move_early_words(words, slightly_over) == [Word(4.6, 5.0, "so"), words[1]]


def test_other_words_heard_without_cutting_are_ignored() -> None:
    words = timed((1.0, 1.4, "hello"), (6.0, 6.4, "there"))
    assert move_early_words(words, timed((3.0, 3.5, "invented"), (6.0, 6.4, "there"))) == words
    assert move_early_words(words, []) == words
    assert move_early_words([], timed((1, 2, "x"))) == []


def test_a_second_pass_is_only_made_for_clips_with_a_long_pause() -> None:
    calls: list[bool] = []

    class Model:
        def __init__(self, second_word_s: float) -> None:
            self.second_word_s = second_word_s

        def transcribe(self, audio: Any, vad_filter: bool = False, **options: Any) -> tuple[Any, None]:
            calls.append(vad_filter)
            first = 1.0 if vad_filter else 3.0
            words = [(first, first + 0.4, "next"), (self.second_word_s, self.second_word_s + 0.4, "at")]
            return [
                SimpleNamespace(words=[SimpleNamespace(start=s, end=e, word=w) for s, e, w in words])
            ], None

    audio = np.zeros(16000, dtype=np.float32)
    assert Transcriber(lambda d: Model(4.0), "cpu", None, "")(audio)[0].start_s == 3.0
    assert calls == [True, False]
    calls.clear()
    assert Transcriber(lambda d: Model(1.5), "cpu", None, "")(audio)[0].start_s == 1.0
    assert calls == [True]


def test_words_the_model_cut_up_are_put_back_together() -> None:
    pieces = [
        Word(0, 1, " Sub"),
        Word(1, 2, "-Athon"),
        Word(2, 3, " 5"),
        Word(3, 4, "'7\","),
        Word(4, 5, " hi"),
    ]
    assert join_pieces(pieces) == [Word(0, 2, " Sub-Athon"), Word(2, 4, " 5'7\","), Word(4, 5, " hi")]


def test_a_lone_dash_is_not_a_word_but_other_signs_are() -> None:
    pieces = [Word(0, 1, " the"), Word(1, 2, " -"), Word(1, 2, "-"), Word(2, 3, " \u266a"), Word(3, 4, " &")]
    assert [w.text for w in join_pieces(pieces)] == [" the", " &"]


def test_languages_without_spaces_keep_their_words_apart() -> None:
    pieces = [Word(0, 1, "\u4eca\u65e5"), Word(1, 2, "\u306f"), Word(2, 3, "\u3002")]
    assert [w.text for w in join_pieces(pieces)] == ["\u4eca\u65e5", "\u306f\u3002"]


def test_the_speech_model_is_kept_with_the_other_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", "chosen-by-the-user")
    cli.keep_models_in(tmp_path)
    assert os.environ["HF_HUB_CACHE"] == "chosen-by-the-user"
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.delenv("HF_HOME", raising=False)
    cli.keep_models_in(tmp_path)
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path.resolve() / "models")


def test_an_unknown_caption_style_is_refused(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.app, ["render", str(tmp_path / "x.mp4"), "--caption-style", "comic"])
    assert result.exit_code == 1
    assert "caption_style" in result.output
