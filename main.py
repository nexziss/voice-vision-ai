#!/usr/bin/env python3
"""CLI entrypoint for live_subtitles.

Usage:
    python main.py --file audio.wav --out subs.srt
    python main.py --mic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from live_subtitles.subtitles import build_srt  # noqa: E402


def transcribe_file(path: str, out: str | None, language: str | None, device: str) -> None:
    from live_subtitles.transcriber import LiveTranscriber

    transcriber = LiveTranscriber(language=language, device=device)
    segments = transcriber.transcribe_file(path)
    srt_text = build_srt(segments)

    if out:
        Path(out).write_text(srt_text, encoding="utf-8")
        print(f"Wrote {len(segments)} subtitle segments to {out}")
    else:
        print(srt_text)


def transcribe_mic(language: str | None, device: str, use_window: bool) -> None:
    from live_subtitles.transcriber import LiveTranscriber

    transcriber = LiveTranscriber(language=language, device=device)

    if use_window:
        _transcribe_mic_to_window(transcriber)
    else:
        _transcribe_mic_to_terminal(transcriber)


def _transcribe_mic_to_terminal(transcriber) -> None:  # noqa: ANN001
    import time

    from live_subtitles.audio_stream import BLOCK_DURATION_SEC, MicrophoneStream
    from live_subtitles.reveal import reveal_steps
    from live_subtitles.streaming import stream_captions

    print("Listening... press Ctrl+C to stop.")
    shown = ""
    padding = " " * 20  # clears leftover characters from a longer previous line
    try:
        with MicrophoneStream() as stream:
            for result in stream_captions(stream.chunks(), transcriber, BLOCK_DURATION_SEC):
                # Animate new characters in one small step at a time instead
                # of jumping straight to the full text, so words appear to
                # flow continuously as they're recognized.
                for step in reveal_steps(shown, result.text):
                    print(f"\r{step}{padding}", end="", flush=True)
                    time.sleep(0.015)
                shown = result.text

                if result.is_final:
                    print()  # commit the line, start the next one fresh
                    shown = ""
    except KeyboardInterrupt:
        print("\nStopped.")


def _transcribe_mic_to_window(transcriber) -> None:  # noqa: ANN001
    """Runs transcription on a background thread and shows results in an
    always-on-top overlay window. The Tk main loop must own the main thread,
    so capture + transcription happen off-thread and feed the window via a
    thread-safe queue (see live_subtitles.overlay).
    """
    import threading

    from live_subtitles.audio_stream import BLOCK_DURATION_SEC, MicrophoneStream
    from live_subtitles.overlay import SubtitleOverlay
    from live_subtitles.streaming import stream_captions

    overlay = SubtitleOverlay()

    def worker() -> None:
        try:
            with MicrophoneStream() as stream:
                for result in stream_captions(stream.chunks(), transcriber, BLOCK_DURATION_SEC):
                    overlay.push_text(result.text, is_final=result.is_final)
        except Exception as exc:  # noqa: BLE001 - surface any error in the window itself
            overlay.push_text(f"[error] {exc}", is_final=True)

    threading.Thread(target=worker, daemon=True).start()
    overlay.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time speech-to-subtitles.")
    parser.add_argument("--file", help="Path to an audio file to transcribe.")
    parser.add_argument("--out", help="Where to write the .srt output (file mode only).")
    parser.add_argument("--mic", action="store_true", help="Transcribe live from the microphone.")
    parser.add_argument("--language", default=None, help="Force a language code, e.g. 'en'.")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device. Use 'cuda' only if you have a working CUDA/cuBLAS install.",
    )
    parser.add_argument(
        "--window",
        action="store_true",
        help="Show live subtitles in an always-on-top window instead of the terminal (--mic only).",
    )
    args = parser.parse_args()

    if args.mic:
        transcribe_mic(args.language, args.device, args.window)
    elif args.file:
        transcribe_file(args.file, args.out, args.language, args.device)
    else:
        parser.error("Specify either --mic or --file.")


if __name__ == "__main__":
    main()
