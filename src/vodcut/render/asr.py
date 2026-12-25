"""Speech to words with faster-whisper, on the GPU if it works and the CPU if not.

Runs on the chosen clips only, never the whole VOD: the cost follows the minutes of output,
not the hours of input.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from vodcut.render.captions import Word

logger = logging.getLogger("vodcut.asr")

SAMPLE_RATE = 16000  # what whisper models are trained on

# (model name, "cuda" or "cpu") -> a faster_whisper.WhisperModel
ModelFactory = Callable[[str, str], Any]


LONG_GAP_S = 1.0
MOVED_S = 0.5
OVERLAP_S = 0.2  # word times of the two passes differ this much without meaning anything


def _plain(word: Word) -> str:
    return "".join(c for c in word.text.casefold() if c.isalnum())


def join_pieces(words: Sequence[Word]) -> list[Word]:
    """Put back together what the model cut up, such as "Sub" + "-Athon" or "5" + "\'7".

    The model starts a word with a space. Without one, a piece that begins with a sign belongs
    to the word before it. Letters are left alone: some languages have no spaces at all.
    Dashes and music notes standing alone are not words.
    """
    joined: list[Word] = []
    for word in words:
        text = word.text
        if not text.strip(" -\u2013\u2014\u2026.\u266a"):
            continue
        if joined and not text[0].isspace() and not text[0].isalnum():
            before = joined[-1]
            joined[-1] = Word(before.start_s, max(before.end_s, word.end_s), before.text + text)
        else:
            joined.append(word)
    return joined


def has_long_gap(words: Sequence[Word]) -> bool:
    return any(b.start_s - a.end_s > LONG_GAP_S for a, b in pairwise(words))


def move_early_words(words: Sequence[Word], uncut: Sequence[Word]) -> list[Word]:
    """Correct words that are shown before a pause although they are said after it.

    The model hears the clip with the silence cut out. If noise before the cut was taken for
    speech, the first word after the pause can be placed on that noise, seconds too early.
    ``uncut`` is the same clip recognised without cutting. Its text is less reliable, so only
    its times are used, and only for the words right before a long gap.
    """
    matcher = SequenceMatcher(None, [_plain(w) for w in words], [_plain(w) for w in uncut], autojunk=False)
    twin = {
        block.a + k: uncut[block.b + k] for block in matcher.get_matching_blocks() for k in range(block.size)
    }
    fixed = list(words)
    for index in range(len(words) - 2, -1, -1):
        following = fixed[index + 1]
        if words[index + 1].start_s - words[index].end_s <= LONG_GAP_S and following == words[index + 1]:
            continue  # neither before a gap, nor before a word that was itself moved
        other = twin.get(index)
        if other is None or other.start_s <= words[index].start_s + MOVED_S:
            continue
        # It must fit before the next word. If not, it is that next word: the same word was said
        # on both sides of the pause, and the second pass only heard the later one.
        if other.start_s < following.start_s and other.end_s <= following.start_s + OVERLAP_S:
            fixed[index] = Word(other.start_s, min(other.end_s, following.start_s), words[index].text)
    return fixed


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
        self.passes = 0  # how often the model has run, for the benchmark

    def expect(self, hotwords: str) -> None:
        """Change the expected words, without loading the model again."""
        self._hotwords = hotwords or None

    def _run(self, audio: npt.NDArray[np.float32]) -> list[Word]:
        # vad_filter drops stretches without speech, where whisper tends to invent words.
        words = self._recognise(audio, vad_filter=True)
        if has_long_gap(words):
            words = move_early_words(words, self._recognise(audio, vad_filter=False))
        return words

    def _recognise(self, audio: npt.NDArray[np.float32], vad_filter: bool) -> list[Word]:
        self.passes += 1
        segments, _info = self._model.transcribe(
            audio,
            language=self._language,
            word_timestamps=True,
            vad_filter=vad_filter,
            hotwords=self._hotwords,
        )
        return join_pieces(
            [
                Word(float(w.start), float(w.end), str(w.word))
                for segment in segments
                for w in segment.words or []
            ]
        )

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
