"""Pure helper functions for formatting transcription segments as subtitles.

Kept free of heavy dependencies (no numpy/whisper/etc.) so they're easy and
fast to unit test.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Segment:
    """A single transcribed chunk of speech."""

    start: float  # seconds
    end: float  # seconds
    text: str


def format_timestamp(seconds: float) -> str:
    """Format a number of seconds as an SRT timestamp: HH:MM:SS,mmm."""
    if seconds < 0:
        raise ValueError("seconds must be non-negative")

    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1_000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def build_srt(segments: list[Segment]) -> str:
    """Render a list of segments as SRT-formatted subtitle text."""
    blocks = []
    for index, segment in enumerate(segments, start=1):
        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        text = segment.text.strip()
        blocks.append(f"{index}\n{start} --> {end}\n{text}\n")

    return "\n".join(blocks)
