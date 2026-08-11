"""Tests for pure subtitle-formatting helpers (no audio/model dependencies)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest  # noqa: E402
from live_subtitles.subtitles import Segment, build_srt, format_timestamp  # noqa: E402


def test_format_timestamp_zero():
    assert format_timestamp(0) == "00:00:00,000"


def test_format_timestamp_sub_second():
    assert format_timestamp(1.234) == "00:00:01,234"


def test_format_timestamp_hours_minutes_seconds():
    # 1h 2m 3.5s
    assert format_timestamp(3723.5) == "01:02:03,500"


def test_format_timestamp_rejects_negative():
    with pytest.raises(ValueError):
        format_timestamp(-1)


def test_build_srt_single_segment():
    segments = [Segment(start=0.0, end=1.5, text="Hello world")]
    srt = build_srt(segments)
    assert srt == "1\n00:00:00,000 --> 00:00:01,500\nHello world\n"


def test_build_srt_multiple_segments_are_numbered_in_order():
    segments = [
        Segment(start=0.0, end=1.0, text="First"),
        Segment(start=1.0, end=2.0, text="Second"),
    ]
    srt = build_srt(segments)
    assert srt.startswith("1\n")
    assert "\n2\n" in srt
    assert "First" in srt
    assert "Second" in srt


def test_build_srt_strips_whitespace_from_text():
    segments = [Segment(start=0.0, end=1.0, text="  padded text  ")]
    srt = build_srt(segments)
    assert "padded text" in srt
    assert "  padded text  " not in srt


def test_build_srt_empty_segments_returns_empty_string():
    assert build_srt([]) == ""
