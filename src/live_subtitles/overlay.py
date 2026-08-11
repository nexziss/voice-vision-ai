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
        self._queue: queue.Queue[str] = queue.Queue()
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

    def push_text(self, text: str) -> None:
        """Queue new subtitle text. Safe to call from any thread."""
        self._queue.put(text)

    def _poll_queue(self) -> None:
        latest = None
        try:
            while True:
                latest = self._queue.get_nowait()
        except queue.Empty:
            pass

        if latest is not None:
            self.label.config(text=latest)

        if not self._closed:
            self.root.after(self._poll_ms, self._poll_queue)

    def run(self) -> None:
        """Blocks until the window is closed. Must be called from the main thread."""
        self.root.after(self._poll_ms, self._poll_queue)
        self.root.mainloop()
