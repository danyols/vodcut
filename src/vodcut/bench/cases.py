"""What is measured: the real functions of the pipeline, on a sample of a real VOD."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vodcut.bench.measure import Case
from vodcut.config import RenderConfig, ScoringConfig
from vodcut.ingest import media
from vodcut.ingest.chat import ChatMessage
from vodcut.pipeline import score_vod
from vodcut.render.asr import Transcriber, whisper_model
from vodcut.render.captions import Caption, ass_document
from vodcut.render.layout import render_command
from vodcut.render.render import CAPTIONS_FILE

CLIP_S = 30.0
SCENE_WEIGHT = 0.5  # what it was before D33; measured to show what leaving it out saves


def sample_command(source: Path, start_s: float, length_s: float, target: Path) -> list[str]:
    """Copy a stretch of a VOD without re-encoding, so decoding it costs what the VOD costs."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start_s:.3f}", "-t", f"{length_s:.3f}", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-avoid_negative_ts", "make_zero",
        str(target),
    ]  # fmt: skip


def shift_chat(chat: Sequence[ChatMessage], start_s: float, length_s: float) -> list[ChatMessage]:
    return [
        ChatMessage(m.t_s - start_s, m.user, m.text) for m in chat if start_s <= m.t_s < start_s + length_s
    ]


def scene_on_gpu_command(sample: Path, cfg: ScoringConfig) -> list[str]:
    command = media.scene_command(sample, cfg.scene_fps, 160)
    at = command.index("-i")
    return [*command[:at], "-hwaccel", "cuda", *command[at:]]


def _speech(name: str, device: str, hotwords: str, audio: Any) -> Any:
    """The first run loads the model, so loading is in the cold time only."""
    loaded: list[Transcriber] = []

    def work() -> str:
        if not loaded:
            loaded.append(Transcriber(lambda d: whisper_model(name, d), device, "en", hotwords))
        speech = loaded[0]
        before = speech.passes
        words = speech(audio)
        if speech.device != device:
            raise RuntimeError(f"fell back to the {speech.device}")
        if not words:
            raise RuntimeError("there is no speech in the middle of the sample; choose another --start")
        return f"{len(words)} words, model run {speech.passes - before}x"  # a long pause needs a 2nd run

    return work


def make_cases(
    sample: Path, chat: Sequence[ChatMessage], folder: Path, scoring: ScoringConfig, render: RenderConfig
) -> list[Case]:
    length_s = media.probe_duration(sample)
    if length_s < CLIP_S:
        raise ValueError(f"the sample is {length_s:.0f} s long, shorter than one {CLIP_S:.0f} s clip")

    def scenes(weight: float) -> ScoringConfig:
        return scoring.model_copy(update={"weights": {**scoring.weights, "scene_change": weight}})

    clip_at = max(0.0, (length_s - CLIP_S) / 2)
    audio = media.decode_clip_audio(sample, clip_at, clip_at + CLIP_S)
    captions = [Caption(t, t + 1.0, "caption") for t in range(int(CLIP_S))]
    (folder / CAPTIONS_FILE).write_text(ass_document(captions), encoding="utf-8")

    def encode(encoder: str) -> None:
        target = folder / f"{encoder}.mp4"
        command = render_command(
            sample.resolve(), target.resolve(), clip_at, clip_at + CLIP_S, None, CAPTIONS_FILE, encoder
        )
        media.run_in(folder, command)

    def scenes_on_gpu() -> None:
        done = subprocess.run(
            scene_on_gpu_command(sample, scoring), capture_output=True, text=True, check=False
        )
        # ffmpeg goes on with the CPU when the GPU cannot decode, and only says so on stderr.
        if done.returncode != 0 or done.stderr.strip():
            raise RuntimeError(done.stderr.strip()[:200] or "ffmpeg failed")

    def choose(cfg: ScoringConfig) -> None:
        score_vod(sample, chat, cfg)

    model = render.whisper_model
    return [
        Case("choose clips", "without scene detection", length_s, lambda: choose(scenes(0.0))),
        Case("choose clips", "with scene detection", length_s, lambda: choose(scenes(SCENE_WEIGHT))),
        Case("decode audio", "CPU", length_s, lambda: void(media.decode_audio_db(sample, scoring.hop_s))),
        Case("scene detection", "CPU", length_s, lambda: void(media.scene_frames(sample, scoring.scene_fps))),
        Case("scene detection", "NVDEC", length_s, scenes_on_gpu),
        Case(f"captions ({model})", "GPU", CLIP_S, _speech(model, "cuda", render.hotwords, audio)),
        Case(f"captions ({model})", "CPU", CLIP_S, _speech(model, "cpu", render.hotwords, audio)),
        Case("encode 1080x1920", "NVENC", CLIP_S, lambda: encode("h264_nvenc")),
        Case("encode 1080x1920", "libx264", CLIP_S, lambda: encode("libx264")),
    ]


def void(value: object) -> None:
    """Throw a result away, so that a function with one can be used as the work of a case."""
