# Voice-Vision AI — Live Subtitles

Real-time speech recognition that turns spoken audio into live subtitles,
using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for
transcription. Works either live from your microphone or on a pre-recorded
audio file, and can export standard `.srt` subtitle files.

## Features

- 🎙️ **Low-latency live captioning** — transcribe your microphone with
  sub-second reaction to speech: a dimmed "live" guess updates every ~0.5s
  while you talk, then commits to a final line as soon as you pause. New
  words animate in with a typewriter-style reveal so captions feel
  continuous rather than jumping between chunks.
- 📄 **File transcription** — transcribe an existing audio file and export it
  as an `.srt` subtitle file.
- 🧩 **Small, dependency-light core** — the SRT formatting logic
  (`src/live_subtitles/subtitles.py`) has no audio/ML dependencies, so it's
  fast to test in isolation.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Transcribe a file to an SRT subtitle file:

```bash
python main.py --file audio.wav --out subs.srt
```

Live captions from your microphone (prints to the terminal, Ctrl+C to stop):

```bash
python main.py --mic
```

Live captions in an always-on-top overlay window instead of the terminal:

```bash
python main.py --mic --window
```

Force a specific language (skips language auto-detection):

```bash
python main.py --file audio.wav --language en
```

## Project layout

```
src/live_subtitles/
├── subtitles.py      # timestamp + SRT formatting (pure functions, unit tested)
├── audio_stream.py    # microphone capture via sounddevice
├── streaming.py       # low-latency partial/final caption state machine (unit tested)
├── reveal.py            # typewriter-reveal animation helper (pure, unit tested)
├── overlay.py          # always-on-top tkinter window for live captions
└── transcriber.py     # faster-whisper wrapper (file + array transcription)
tests/
├── test_subtitles.py  # unit tests for the SRT formatting logic
├── test_streaming.py  # unit tests for the streaming caption state machine
└── test_reveal.py     # unit tests for the reveal animation helper
main.py                 # CLI entrypoint
```

## Running tests

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
