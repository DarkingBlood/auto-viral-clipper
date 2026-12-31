# Auto Viral Clipper

An open-source Python tool that automatically analyzes long-form videos, extracts the highest-energy highlights based on audio amplitude, crops them into a 9:16 vertical format with **AI-powered Smart Face Framing**, and burns in **Automatic AI Subtitles** via OpenAI Whisper.

## Features
- **Audio Energy Detection:** Automatically finds the most engaging moments.
- **Smart Face Framing (OpenCV):** Tracks the speaker's face to keep them centered during 9:16 vertical cropping.
- **AI Auto-Subtitles (Whisper):** Transcribes speech and renders burned-in captions automatically.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python viral_clipper.py input_video.mp4 -o output_shorts.mp4 -d 5 -n 3
```

To disable subtitles:
```bash
python viral_clipper.py input_video.mp4 --no-subtitles
```

