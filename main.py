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


def transcribe_mic(language: str | None, device: str) -> None:
    from live_subtitles.audio_stream import MicrophoneStream
    from live_subtitles.subtitles import format_timestamp
    from live_subtitles.transcriber import LiveTranscriber

    transcriber = LiveTranscriber(language=language, device=device)
    print("Listening... press Ctrl+C to stop.")
    try:
        with MicrophoneStream() as stream:
            for segment in transcriber.transcribe_stream(stream.chunks()):
                start = format_timestamp(segment.start)
                print(f"[{start}] {segment.text.strip()}")
    except KeyboardInterrupt:
        print("\nStopped.")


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
    args = parser.parse_args()

    if args.mic:
        transcribe_mic(args.language, args.device)
    elif args.file:
        transcribe_file(args.file, args.out, args.language, args.device)
    else:
        parser.error("Specify either --mic or --file.")


if __name__ == "__main__":
    main()
