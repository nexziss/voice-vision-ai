"""Tests for the low-latency streaming caption state machine.

Uses a fake transcriber (no faster-whisper/model dependency) so these run
fast and deterministically.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live_subtitles.streaming import StreamingResult, stream_captions  # noqa: E402

BLOCK_DURATION_SEC = 0.3


class FakeTranscriber:
    """Returns text based on how many chunks it's been given, in order."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = iter(texts)
        self.call_count = 0

    def transcribe_array(self, audio: np.ndarray) -> str:
        self.call_count += 1
        return next(self._texts, "")


def speech_chunk(n: int = 100) -> np.ndarray:
    return np.full(n, 0.5, dtype=np.float32)  # well above the silence threshold


def silence_chunk(n: int = 100) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


def test_no_speech_yields_nothing():
    transcriber = FakeTranscriber(["should not be called"])
    chunks = [silence_chunk() for _ in range(5)]
    results = list(stream_captions(iter(chunks), transcriber, BLOCK_DURATION_SEC))
    assert results == []
    assert transcriber.call_count == 0


def test_speech_then_pause_yields_one_final_result():
    transcriber = FakeTranscriber(["hello world"])
    # A single short speech block followed by enough silence (0.7s, i.e. 3
    # blocks at 0.3s) to trigger finalization before any partial update is
    # due (PARTIAL_UPDATE_SEC is 1.0s) -- finalize takes priority when both
    # thresholds are crossed on the same block.
    chunks = [speech_chunk()] + [silence_chunk() for _ in range(3)]
    results = list(stream_captions(iter(chunks), transcriber, BLOCK_DURATION_SEC))
    assert results == [StreamingResult(text="hello world", is_final=True)]


def test_long_speech_yields_partial_before_final():
    # PARTIAL_UPDATE_SEC is 1.0s; at 0.3s/block that's ~4 blocks of speech
    # before a partial fires, well before any silence.
    transcriber = FakeTranscriber(["hello", "hello world"])
    chunks = [speech_chunk() for _ in range(5)] + [silence_chunk() for _ in range(3)]
    results = list(stream_captions(iter(chunks), transcriber, BLOCK_DURATION_SEC))

    assert len(results) == 2
    assert results[0] == StreamingResult(text="hello", is_final=False)
    assert results[1] == StreamingResult(text="hello world", is_final=True)


def test_empty_transcription_result_is_not_yielded():
    transcriber = FakeTranscriber([""])
    chunks = [speech_chunk() for _ in range(3)] + [silence_chunk() for _ in range(3)]
    results = list(stream_captions(iter(chunks), transcriber, BLOCK_DURATION_SEC))
    assert results == []
