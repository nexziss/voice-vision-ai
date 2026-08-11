"""Low-latency live captions: buffer small audio chunks, show frequent
partial results while the user is speaking, and finalize on a pause.

A single big re-transcription per chunk (see LiveTranscriber.transcribe_stream)
only updates every few seconds because Whisper's own VAD needs several
seconds of audio to reliably detect speech. This module instead does its
own lightweight energy-based voice detection on small (e.g. 0.3s) chunks,
so it can react to speech starting/stopping quickly, while still handing
Whisper a large-enough buffer to transcribe accurately.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# RMS amplitude above which a chunk is considered speech rather than silence.
# float32 PCM is in [-1, 1]; typical quiet speech is well above 0.01, typical
# room noise/silence is well below it. Tune upward if background noise
# triggers false "speaking" detection, downward if quiet speech is missed.
SILENCE_RMS_THRESHOLD = 0.01

# How much continuous silence ends the current utterance (finalizes it).
SILENCE_HANG_SEC = 0.7

# How often to refresh the "partial" (still-speaking) caption. Kept below
# SILENCE_HANG_SEC so a partial always appears before the eventual final
# line, and low enough that captions feel continuous rather than chunky.
PARTIAL_UPDATE_SEC = 0.5

# Safety cap so one long run-on sentence still updates periodically.
MAX_UTTERANCE_SEC = 12.0


@dataclass
class StreamingResult:
    """A caption update: either a live partial guess or a finalized line."""

    text: str
    is_final: bool


class ArrayTranscriber(Protocol):
    def transcribe_array(self, audio: np.ndarray) -> str: ...


def _rms(chunk: np.ndarray) -> float:
    if len(chunk) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk))))


def stream_captions(
    chunks: Iterator[np.ndarray],
    transcriber: ArrayTranscriber,
    block_duration_sec: float,
    silence_threshold: float = SILENCE_RMS_THRESHOLD,
) -> Iterator[StreamingResult]:
    """Consume small raw audio chunks, yield low-latency partial/final captions."""
    buffer: list[np.ndarray] = []
    buffered_sec = 0.0
    silence_sec = 0.0
    since_partial_sec = 0.0
    speaking = False

    for chunk in chunks:
        is_speech = _rms(chunk) > silence_threshold

        if is_speech:
            speaking = True
            silence_sec = 0.0
        elif not speaking:
            continue  # silence before any speech has started: nothing to do
        else:
            silence_sec += block_duration_sec

        buffer.append(chunk)
        buffered_sec += block_duration_sec
        since_partial_sec += block_duration_sec

        should_finalize = silence_sec >= SILENCE_HANG_SEC or buffered_sec >= MAX_UTTERANCE_SEC
        should_show_partial = not should_finalize and since_partial_sec >= PARTIAL_UPDATE_SEC

        if should_finalize:
            text = transcriber.transcribe_array(np.concatenate(buffer))
            if text:
                yield StreamingResult(text=text, is_final=True)
            buffer = []
            buffered_sec = silence_sec = since_partial_sec = 0.0
            speaking = False
        elif should_show_partial:
            text = transcriber.transcribe_array(np.concatenate(buffer))
            if text:
                yield StreamingResult(text=text, is_final=False)
            since_partial_sec = 0.0
