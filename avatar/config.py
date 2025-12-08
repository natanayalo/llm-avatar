import os

# Configuration constants for the avatar.

# Default chat model (can be overridden via env if desired)
MODEL_NAME = "openhermes:7b-mistral-v2.5-q4_K_M"

# Ollama generation options (tune for latency vs richness)
LLM_OPTIONS = {
    "num_predict": 80,      # cap tokens to keep replies short
    "temperature": 0.7,
}

# TTS settings
TTS_ENGINE = os.getenv("TTS_ENGINE", "xtts")  # "xtts" or "piper"
XTTS_MODEL_ID = os.getenv("XTTS_MODEL_ID", "tts_models/multilingual/multi-dataset/xtts_v2")
XTTS_SPEAKER_WAV = os.getenv("XTTS_SPEAKER_WAV")  # optional path to reference voice
XTTS_LANGUAGE = os.getenv("XTTS_LANGUAGE", "en")
XTTS_SPEAKER_WAVS = [
    p.strip()
    for p in os.getenv("XTTS_SPEAKER_WAVS", "").split(",")
    if p.strip()
]
XTTS_SPEAKER = os.getenv("XTTS_SPEAKER")  # optional preset speaker id/name
XTTS_DEVICE = os.getenv("XTTS_DEVICE")  # optional explicit device (cpu/xpu/cuda)

# OpenVoice (optional engine)
OPENVOICE_ROOT = os.getenv("OPENVOICE_ROOT", os.path.join(os.getcwd(), "OpenVoice"))
OPENVOICE_REF_WAV = os.getenv("OPENVOICE_REF_WAV")  # reference voice path
OPENVOICE_SPEAKER = os.getenv("OPENVOICE_SPEAKER", "default")  # one of the speaker names in config.json
OPENVOICE_DEVICE = os.getenv("OPENVOICE_DEVICE")  # cpu by default; set cuda if you have NVIDIA
OPENVOICE_TAU = float(os.getenv("OPENVOICE_TAU", "0.3"))
OPENVOICE_TRACE = os.getenv("OPENVOICE_TRACE", "0") == "1"  # optional timing trace

# Piper settings (CLI-based)
PIPER_EXECUTABLE = os.getenv("PIPER_EXECUTABLE", "piper")
PIPER_MODEL_PATH = os.getenv("PIPER_MODEL_PATH")  # required if using piper engine
PIPER_SPEAKER = os.getenv("PIPER_SPEAKER")  # optional speaker id/name
PIPER_LENGTH_SCALE = float(os.getenv("PIPER_LENGTH_SCALE", "1.0"))
PIPER_NOISE_SCALE = float(os.getenv("PIPER_NOISE_SCALE", "0.667"))
PIPER_NOISE_W = float(os.getenv("PIPER_NOISE_W", "0.8"))

# Edge voice profiles to add variation
EDGE_VOICE_PROFILES = [
    {"name": "base", "voice": "en-US-LunaNeural"},
    {"name": "bright", "voice": "en-US-NancyMultilingualNeural"},
    {"name": "casual", "voice": "en-US-SaraNeural"},
    {"name": "romantic", "voice": "en-GB-SoniaNeural", "pitch": "-2Hz", "rate": "-5%"},
    {"name": "enthusiastic", "voice": "en-US-AvaNeural", "rate": "+5%", "pitch": "+1Hz"},
    {"name": "evil", "voice": "en-US-AvaNeural"},
    {"name": "whisper", "voice": "en-GB-AdaMultilingualNeural", "pitch": "-4Hz", "rate": "-5%"},
]

# Keyword cues to pick a profile (checked in order)
PROFILE_KEYWORDS = [
    ("whisper", ["shh", "quiet", "whisper"]),
    # ("bright", ["haha", "hehe", "lol", "yay", "yay!", "woo", "giggle", "uwu"]),
    ("romantic", ["mmm", "blush", "blushes", "flattered", "romantic", "love", "<3"]),
    ("enthusiastic", ["excited", "so excited", "woohoo", "hyped", "let's go", "can't wait", "Ohh", "yess", "oh wow"]),
    ("evil", ["mwahaha", "evil", "villain", "dark lord", "sinister", "oh yes"]),
    ("casual", ["hmm", "uh", "umm", "...", "maybe"]),
]
SYSTEM_PROMPT = """You are a friendly, engaging anime-style virtual assistant. 
Be expressive, playful, and stay fully in character at all times."""

HISTORY_MAX_MESSAGES = 12

# Voice activity detection and recording parameters
SAMPLE_RATE = 16000
FRAME_SIZE = 1024
MAX_DURATION_S = 15.0
MIN_SPEECH_S = 0.5
SILENCE_S = 0.8
VAD_RMS = 0.01
