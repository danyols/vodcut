"""Render command building. Whether ffmpeg accepts it is tested in tests/integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from vodcut.render.layout import Box, render_command, video_filter


def test_box_must_lie_inside_the_frame() -> None:
    Box(0, 0, 1, 1)
    for bad in [(-0.1, 0, 0.5, 0.5), (0.6, 0, 0.5, 0.5), (0, 0, 0, 0.5)]:
        with pytest.raises(ValueError, match="frame"):
            Box(*bad)


def test_split_layout_stacks_the_facecam_above_the_gameplay() -> None:
    graph = video_filter(Box(0.0, 0.1, 0.25, 0.3), captions=None)
    assert "crop=w=iw*0.25:h=ih*0.3:x=iw*0:y=ih*0.1" in graph
    assert "[cam][game]vstack" in graph


def test_without_a_facecam_the_whole_picture_is_kept_over_a_blur() -> None:
    graph = video_filter(None, captions=None)
    assert "vstack" not in graph
    assert "overlay" in graph


def test_captions_are_burned_in_last_by_bare_file_name() -> None:
    """A Windows path inside a filter needs three levels of escaping; a bare name needs none."""
    graph = video_filter(None, captions="captions.ass")
    assert graph.endswith("subtitles=filename=captions.ass[out]")
    with pytest.raises(ValueError, match="bare file name"):
        video_filter(None, captions="C:/x/captions.ass")


def command(encoder: str) -> list[str]:
    return render_command(Path("in put.mp4"), Path("out.mp4"), 12.5, 42.5, None, None, encoder)


def test_seeks_before_the_input_and_limits_the_length() -> None:
    args = command("libx264")
    assert args.index("-ss") < args.index("-i")
    assert args[args.index("-ss") + 1] == "12.500"
    assert args[args.index("-t") + 1] == "30.000"
    assert args[args.index("-i") + 1] == "in put.mp4"


def test_each_encoder_gets_its_own_quality_option() -> None:
    assert "-crf" in command("libx264")
    assert "-cq" in command("h264_nvenc")
    with pytest.raises(ValueError, match="encoder"):
        command("mystery")


def test_an_empty_clip_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        render_command(Path("a"), Path("b"), 5, 5, None, None, "libx264")
