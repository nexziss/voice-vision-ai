"""Tests for the pure text-reveal animation helper."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live_subtitles.reveal import reveal_steps  # noqa: E402


def test_reveal_from_empty_ends_with_full_target():
    steps = reveal_steps("", "hello world")
    assert steps[-1] == "hello world"


def test_reveal_from_empty_is_monotonically_growing():
    steps = reveal_steps("", "hello world")
    lengths = [len(s) for s in steps]
    assert lengths == sorted(lengths)
    assert lengths[-1] == len("hello world")


def test_extension_only_reveals_new_suffix():
    steps = reveal_steps("hello", "hello world")
    for step in steps:
        assert step.startswith("hello")
    assert steps[-1] == "hello world"


def test_no_change_returns_single_step_equal_to_target():
    assert reveal_steps("same text", "same text") == ["same text"]


def test_non_extension_reveals_from_scratch():
    # e.g. a correction that isn't a simple extension of what's shown.
    steps = reveal_steps("hello wprld", "hello world")
    assert steps[-1] == "hello world"
    assert steps[0] != "hello wprld"


def test_shorter_target_reveals_from_scratch():
    # "hello" isn't an extension of "hello world", so it's animated in from
    # scratch rather than treated as a truncation of what's on screen.
    steps = reveal_steps("hello world", "hello")
    assert steps[-1] == "hello"
    assert steps[0] != "hello world"


def test_respects_max_steps_upper_bound():
    steps = reveal_steps("", "a" * 100, max_steps=8)
    assert len(steps) <= 8
