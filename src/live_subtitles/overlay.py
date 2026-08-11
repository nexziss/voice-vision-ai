"""A minimal always-on-top window that shows the latest live subtitle line.

Built on tkinter (stdlib, no extra dependency). Transcription runs on a
background thread and pushes text into a thread-safe queue; the window
polls that queue on the Tk main loop, since Tk itself must run on the
main thread.
"""

from __future__ import annotations

import queue
import tkinter as tk


class SubtitleOverlay:
    """A small always-on-top window displaying the latest subtitle text."""

    def __init__(self, width: int = 900, height: int = 140, poll_ms: int = 100) -> None:
        self._queue: queue.Queue[tuple[str, bool]] = queue.Queue()
        self._poll_ms = poll_ms
        self._closed = False

        self.root = tk.Tk()
        self.root.title("Live Subtitles")
        self.root.attributes("-topmost", True)
        self.root.configure(bg="black")
        self.root.geometry(f"{width}x{height}")

        self.label = tk.Label(
            self.root,
            text="Listening...",
            font=("Segoe UI", 22, "bold"),
            fg="white",
            bg="black",
            wraplength=width - 40,
            justify="center",
        )
        self.label.pack(expand=True, fill="both", padx=20, pady=20)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self._closed = True
        self.root.destroy()

    def push_text(self, text: str, is_final: bool = True) -> None:
        """Queue new subtitle text. Safe to call from any thread.

        `is_final=False` marks a live, still-being-refined guess (shown
        dimmed); `is_final=True` marks a settled line (shown bold white).
        """
        self._queue.put((text, is_final))

    def _poll_queue(self) -> None:
        latest = None
        try:
            while True:
                latest = self._queue.get_nowait()
        except queue.Empty:
            pass

        if latest is not None:
            text, is_final = latest
            self.label.config(
                text=text,
                fg="white" if is_final else "#999999",
                font=("Segoe UI", 22, "bold" if is_final else "normal"),
            )

        if not self._closed:
            self.root.after(self._poll_ms, self._poll_queue)

    def run(self) -> None:
        """Blocks until the window is closed. Must be called from the main thread."""
        self.root.after(self._poll_ms, self._poll_queue)
        self.root.mainloop()
