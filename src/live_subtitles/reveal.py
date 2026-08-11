"""Pure helper for animating text updates as an incremental "reveal".

Shared between the terminal printer and the overlay window so both give the
same "letters keep flowing forward" feel without duplicating the logic, and
so the logic itself can be unit tested without a display or event loop.
"""

from __future__ import annotations


def reveal_steps(current: str, target: str, max_steps: int = 8) -> list[str]:
    """Return the sequence of intermediate strings to animate from `current`
    to `target`, a few characters at a time.

    If `target` extends `current` (the common case while a phrase is still
    being spoken), only the new suffix is revealed incrementally, so already
    -shown letters don't get redrawn. Otherwise (a new utterance started, or
    a correction made the text shorter) `target` is revealed from scratch.
    The final element of the returned list is always `target` itself.
    """
    start = len(current) if target.startswith(current) else 0
    remaining = len(target) - start

    if remaining <= 0:
        return [target]

    # Ceiling division so the number of steps never exceeds max_steps.
    step = max(1, -(-remaining // max_steps))
    steps = []
    index = start
    while index < len(target):
        index = min(len(target), index + step)
        steps.append(target[:index])
    return steps
