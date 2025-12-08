# LLM Avatar (Voice)

Voice-activated chat loop that listens for speech, transcribes with Whisper, sends to an Ollama model, and replies with Edge TTS playback.

## Setup
1) Create venv and install deps:
```bash
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
2) Ensure audio input/output devices are available (mic + speakers).
3) Make sure the Ollama model is pulled locally (default: `openhermes:7b-mistral-v2.5-q4_K_M`).

## Run
```bash
.\.venv\Scripts\activate
python main.py
```
Speak normally; recording stops after you finish talking (silence-detected). The assistant replies via speech and prints text.

## Structure
- `main.py`: Orchestrates init and the listen → transcribe → chat → speak loop.
- `avatar/config.py`: Model names, system prompt, history cap, audio/VAD parameters.
- `avatar/audio.py`: Audio init, voice-activated recording, and Edge TTS playback.
- `avatar/asr.py`: Whisper model loading and transcription.
- `avatar/chat.py`: Ollama chat wrapper and history trimming.
- `timing_probe.py`: Single-turn timing breakdown (capture/ASR/LLM/TTS).
### TTS backends and expressiveness
- Default: Edge TTS with a few voice profiles. Simple keyword cues pick a profile per turn.
- Optional: Piper (CLI) if you have a Piper model `.onnx` and executable. Set `TTS_ENGINE=piper`, configure `PIPER_MODEL_PATH`, etc.
- Optional: Coqui XTTS v2 (voice cloning, multilingual). Set `TTS_ENGINE=xtts` and optional speaker wav(s). Requires MSVC build tools on Windows.

## Tuning
Adjust VAD/recording params in `avatar/config.py`:
- `VAD_RMS`: RMS threshold; raise to ignore noise, lower if speech is missed.
- `SILENCE_S`: Silence duration before stopping recording.
- `MIN_SPEECH_S`: Minimum captured speech length to accept.
- `MAX_DURATION_S`: Hard cap on recording length.

## Notes
- Current flow is chunked (utterance-level). For lower latency, add streaming ASR/TTS and overlap stages.
- Temporary audio files are cleaned per turn; history is bounded to avoid oversized contexts.

## Optional: Coqui XTTS v2 TTS (voice cloning)
- Install dependencies (already in `requirements.txt`): `TTS` (uses PyTorch).
- Set env vars before running to switch TTS backend:
  - `TTS_ENGINE=xtts` to use XTTS instead of Edge.
- `XTTS_MODEL_ID` to override the XTTS model (default `tts_models/multilingual/multi-dataset/xtts_v2`).
- `XTTS_SPEAKER_WAV` with a path to a reference audio file to clone.
- `XTTS_SPEAKER_WAVS` comma-separated list to map multiple profiles (base/bright/casual/whisper) to different reference voices.
- `XTTS_LANGUAGE` (default `en`).
- If XTTS fails, it will fall back to Edge TTS automatically.
- Piper (requires piper CLI and voice model):
  - `TTS_ENGINE=piper`
  - `PIPER_MODEL_PATH=/path/to/voice.onnx`
  - Optional: `PIPER_EXECUTABLE` (default `piper`), `PIPER_SPEAKER`, `PIPER_LENGTH_SCALE`, `PIPER_NOISE_SCALE`, `PIPER_NOISE_W`.
