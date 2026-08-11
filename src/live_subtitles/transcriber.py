"""Speech-to-text transcription backed by faster-whisper."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .subtitles import Segment

DEFAULT_MODEL_SIZE = "base"
DEFAULT_DEVICE = "cpu"


class LiveTranscriber:
    """Thin wrapper around faster-whisper for file and streaming transcription."""

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL_SIZE,
        language: str | None = None,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        # Imported lazily so importing this module doesn't require the model
        # weights / ctranslate2 backend unless transcription is actually used.
        from faster_whisper import WhisperModel

        self.language = language
        # device defaults to "cpu" rather than ctranslate2's "auto": on a
        # machine with an NVIDIA GPU but no CUDA/cuBLAS runtime installed,
        # "auto" picks "cuda" and fails with
        # "Library cublas64_12.dll is not found or cannot be loaded".
        # Pass device="cuda" explicitly if you have a working CUDA setup.
        self._model = WhisperModel(model_size, device=device, compute_type="int8")

    def transcribe_file(self, audio_path: str | Path) -> list[Segment]:
        """Transcribe a full audio file and return its segments."""
        raw_segments, _info = self._model.transcribe(str(audio_path), language=self.language)
        return [Segment(start=s.start, end=s.end, text=s.text) for s in raw_segments]

    def transcribe_stream(self, chunks: Iterator[np.ndarray]) -> Iterator[Segment]:
        """Transcribe streaming mic audio, yielding segments as they're recognized.

        Simple mode: each chunk from `chunks` is transcribed independently, so
        chunks need to be several seconds long for Whisper's VAD to recognize
        speech in them at all. For low-latency live captions, prefer feeding
        small chunks through `live_subtitles.streaming.stream_captions`
        instead, which does its own buffering and calls `transcribe_array`.
        """
        elapsed = 0.0
        for chunk in chunks:
            duration = len(chunk) / 16_000
            raw_segments, _info = self._model.transcribe(
                chunk, language=self.language, vad_filter=True
            )
            for s in raw_segments:
                yield Segment(start=elapsed + s.start, end=elapsed + s.end, text=s.text)
            elapsed += duration

    def transcribe_array(self, audio: np.ndarray) -> str:
        """Transcribe a raw mono float32 array (16kHz) and return the joined text.

        Used for low-latency streaming, where a growing buffer of audio is
        re-transcribed frequently rather than waiting for one large chunk.
        """
        raw_segments, _info = self._model.transcribe(
            audio, language=self.language, vad_filter=False
        )
        return " ".join(s.text.strip() for s in raw_segments).strip()
