"""Microphone audio capture as a blocking generator of numpy chunks."""

from __future__ import annotations

import queue
from collections.abc import Iterator

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000  # Hz, matches what Whisper models expect
CHANNELS = 1
# Kept small so live_subtitles.streaming can react to speech starting and
# stopping quickly. These blocks are NOT transcribed individually — they're
# buffered and re-transcribed as a group by streaming.stream_captions, which
# is what actually needs several seconds of audio to work well.
BLOCK_DURATION_SEC = 0.3


class MicrophoneStream:
    """Yields mono float32 PCM chunks captured from the default input device."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        block_duration_sec: float = BLOCK_DURATION_SEC,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = int(sample_rate * block_duration_sec)
        self.device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            print(f"[audio_stream] status: {status}")
        self._queue.put(indata.copy().reshape(-1))

    def __enter__(self) -> "MicrophoneStream":
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=CHANNELS,
            blocksize=self.block_size,
            device=self.device,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def chunks(self) -> Iterator[np.ndarray]:
        """Blocks and yields audio chunks until the stream is closed."""
        while self._stream is not None:
            yield self._queue.get()
