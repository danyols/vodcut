"""Speech to words with faster-whisper, on the GPU if it works and the CPU if not.

Runs on the chosen clips only, never the whole VOD: the cost follows the minutes of output,
not the hours of input.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from vodcut.render.captions import Word

logger = logging.getLogger("vodcut.asr")

SAMPLE_RATE = 16000  # what whisper models are trained on

# (model name, "cuda" or "cpu") -> a faster_whisper.WhisperModel
ModelFactory = Callable[[str, str], Any]


class AsrError(RuntimeError):
    """Speech recognition failed on the CPU too, so there is nothing left to fall back to."""


class Transcriber:
    """A loaded model. Loading is slow, so one is shared by every clip of a run.

    If the GPU fails part-way through a run (out of memory, say), the clip is done again on
    the CPU, and so are the clips after it.
    """

    def __init__(self, make: Callable[[str], Any], device: str, language: str | None, hotwords: str) -> None:
        self._make = make
        self.device = device
        self._language = language
        self._hotwords = hotwords or None
        self._model = make(device)

    def expect(self, hotwords: str) -> None:
        """Change the expected words, without loading the model again."""
        self._hotwords = hotwords or None

    def _run(self, audio: npt.NDArray[np.float32]) -> list[Word]:
        # vad_filter drops stretches without speech, where whisper tends to invent words.
        segments, _info = self._model.transcribe(
            audio,
            language=self._language,
            word_timestamps=True,
            vad_filter=True,
            hotwords=self._hotwords,
        )
        return [
            Word(float(w.start), float(w.end), str(w.word))
            for segment in segments
            for w in segment.words or []
        ]

    def check(self) -> None:
        """Run once on silence. Without the VAD filter, or silence would never reach the model."""
        segments, _info = self._model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
        list(segments)  # lazy: nothing has run until this

    def __call__(self, audio: npt.NDArray[np.float32]) -> list[Word]:
        try:
            return self._run(audio)
        except Exception as exc:  # native libraries raise many types
            if self.device == "cpu":
                raise AsrError(f"speech recognition failed: {exc}") from exc
            _log_fallback(exc)
        self.device = "cpu"
        self._model = self._make("cpu")
        return self(audio)


def _log_fallback(exc: Exception) -> None:
    logger.warning("speech recognition falls back to the CPU: %s: %s", type(exc).__name__, exc)


def whisper_model(name: str, device: str) -> Any:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from vodcut.gpu_runtime import register_nvidia_dll_dirs

    register_nvidia_dll_dirs()
    import ctranslate2
    import faster_whisper

    from vodcut.doctor import pick_compute_type

    if device == "cpu":
        return faster_whisper.WhisperModel(name, device="cpu", compute_type="int8")
    supported = sorted(ctranslate2.get_supported_compute_types("cuda"))
    return faster_whisper.WhisperModel(name, device="cuda", compute_type=pick_compute_type(supported))


def load_transcriber(
    name: str, language: str | None, hotwords: str, make: ModelFactory = whisper_model
) -> Transcriber:
    """Load the model on the GPU and prove it runs; otherwise log why and use the CPU.

    The proof is a real inference: a missing CUDA library only shows up when the model
    runs, not when it loads.
    """

    def build(device: str) -> Any:
        return make(name, device)

    try:
        transcriber = Transcriber(build, "cuda", language, hotwords)
        transcriber.check()
        return transcriber
    except Exception as exc:  # whatever went wrong, it means "no GPU"
        _log_fallback(exc)
    return Transcriber(build, "cpu", language, hotwords)
