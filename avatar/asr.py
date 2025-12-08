import os
import shutil
import subprocess
from contextlib import suppress

import whisper
from whisper import audio as whisper_audio

WHISPER_MODEL = None


def init_asr():
    """Lazy-load Whisper model."""
    ensure_ffmpeg()

    global WHISPER_MODEL
    if WHISPER_MODEL is None:
        WHISPER_MODEL = whisper.load_model("base")


def ensure_ffmpeg():
    """Ensure ffmpeg is available and wired into whisper."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        whisper_audio.FFMPEG_PATH = system_ffmpeg
        return

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is required for Whisper audio decoding; install it and ensure it is on PATH, "
            "or install imageio-ffmpeg to auto-download a local binary."
        ) from exc

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    if not os.path.isfile(ffmpeg_path):
        raise RuntimeError("ffmpeg binary not found even after imageio-ffmpeg setup.")

    # Verify the binary actually executes; if not, fail fast.
    try:
        subprocess.run([ffmpeg_path, "-version"], check=True, capture_output=True)
    except Exception as exc:
        raise RuntimeError(f"ffmpeg binary failed to run: {exc}") from exc

    ffmpeg_dir = os.path.dirname(ffmpeg_path)
    alias_path = os.path.join(ffmpeg_dir, "ffmpeg.exe")
    if not os.path.isfile(alias_path):
        with suppress(Exception):
            shutil.copyfile(ffmpeg_path, alias_path)

    whisper_audio.FFMPEG_PATH = alias_path if os.path.isfile(alias_path) else ffmpeg_path
    os.environ.setdefault("FFMPEG_BINARY", whisper_audio.FFMPEG_PATH)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def transcribe(audio_path: str) -> str:
    ensure_ffmpeg()
    result = WHISPER_MODEL.transcribe(audio_path, language="en")
    return result["text"].strip()
