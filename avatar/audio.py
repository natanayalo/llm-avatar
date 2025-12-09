import asyncio
import os
import tempfile
import sys
import io
from contextlib import suppress, redirect_stdout, redirect_stderr
import subprocess
import shutil
import time

import numpy as np
import pygame
import sounddevice as sd
import soundfile as sf
import torch
import torchaudio
from torch.serialization import add_safe_globals

# Force XTTS to avoid torchcodec load path; we'll rely on torch.load directly.
os.environ.setdefault("COQUI_TTS_USE_TORCHCODEC", "0")
os.environ.setdefault("TORCHAUDIO_USE_TORCHCODEC", "0")

# Force torch.load to allow full checkpoint loading (trusted local XTTS model).
_orig_torch_load = torch.load

def _torch_load_allow_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)

torch.load = _torch_load_allow_pickle

# Force torchaudio to avoid torchcodec by overriding load.
def _safe_torchaudio_load(path, *args, **kwargs):
    data, sr = sf.read(path, dtype="float32")
    if data.ndim == 1:
        data = data[:, None]
    return torch.from_numpy(data).transpose(0, 1), sr

torchaudio.load = _safe_torchaudio_load
with suppress(Exception):
    torchaudio.set_audio_backend("soundfile")

try:
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import XttsAudioConfig
    from TTS.tts.models.xtts import XttsArgs
    from TTS.config.shared_configs import BaseDatasetConfig
except Exception:  # pragma: no cover - optional
    XttsConfig = None
    XttsAudioConfig = None
    XttsArgs = None
    BaseDatasetConfig = None

from . import config

XTTS_MODEL = None
_PATCHED_SYNTH_DEVICE = None
_OPENVOICE_CACHE = {}


def init_audio():
    """Initialize audio playback; raise helpful error on failure."""
    try:
        pygame.mixer.init()
    except pygame.error as exc:
        raise RuntimeError(f"Audio init failed: {exc}") from exc


async def speak(text: str, profile_hint: dict | None = None):
    """Generate speech audio and play it back."""
    clean_text, profile_override = _extract_action_tags(text)
    if config.KEEP_ACTION_TAGS:
        clean_text = text  # preserve original tags when flag is set
    profile = profile_override or profile_hint or select_profile(clean_text)
    engine = config.TTS_ENGINE.lower()
    if engine == "xtts":
        await _speak_xtts(clean_text, profile)
        return
    if engine == "openvoice":
        await _speak_openvoice(clean_text, profile)
        return
    if engine == "piper":
        await _speak_piper(clean_text, profile)
        return
    raise RuntimeError(f"Unsupported TTS engine: {engine}")


def _ensure_speaker_required(speaker_provided: bool):
    if not speaker_provided:
        raise RuntimeError(
            "XTTS model is multi-speaker; set XTTS_SPEAKER_WAV (recommended) "
            "or XTTS_SPEAKER to a valid preset name."
        )


def select_profile(text: str) -> dict:
    """Pick a voice profile based on simple keyword cues."""
    lower = text.lower()
    for name, keywords in config.PROFILE_KEYWORDS:
        if any(k in lower for k in keywords):
            return _get_profile(name)
    return _get_profile("base")


def _get_profile(name: str) -> dict:
    for p in config.VOICE_PROFILES:
        if p["name"] == name:
            return p
    return config.VOICE_PROFILES[0]


def _extract_action_tags(text: str) -> tuple[str, dict | None]:
    """
    Strip simple action tags like *giggles* and map to profile hints.
    Returns cleaned text and an optional profile dict override.
    """
    import re

    action_map = {
        "giggle": "bright",
        "giggles": "bright",
        "laugh": "bright",
        "laughs": "bright",
        "blush": "romantic",
        "blushes": "romantic",
        "flattered": "romantic",
        "love": "romantic",
        "romantic": "romantic",
        "excited": "enthusiastic",
        "so excited": "enthusiastic",
        "woohoo": "enthusiastic",
        "hyped": "enthusiastic",
        "let's go": "enthusiastic",
        "can't wait": "enthusiastic",
        "mwahaha": "evil",
        "evil": "evil",
        "villain": "evil",
        "dark lord": "evil",
        "sinister": "evil",
        "whisper": "whisper",
        "whispers": "whisper",
        "shh": "whisper",
        "sigh": "casual",
        "sighs": "casual",
        "hmm": "casual",
    }

    matches = list(re.finditer(r"\*([^*]+)\*", text))
    profile = None
    for m in matches:
        cue = m.group(1).strip().lower()
        for key, prof in action_map.items():
            if key in cue:
                profile = _get_profile(prof)
                break
        if profile:
            break

    clean = re.sub(r"\*[^*]+\*", "", text).strip()
    clean = re.sub(r"\s{2,}", " ", clean)
    return clean, profile


async def _speak_piper(text: str, profile: dict):
    """Generate speech with Piper (CLI) and play it back."""
    if not config.PIPER_MODEL_PATH:
        raise RuntimeError("PIPER_MODEL_PATH is required for piper TTS.")
    exe = config.PIPER_EXECUTABLE
    if shutil.which(exe) is None:
        raise RuntimeError(f"Piper executable '{exe}' not found on PATH.")

    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = [
        exe,
        "--model",
        config.PIPER_MODEL_PATH,
        "--output_file",
        tmp,
        "--length_scale",
        str(config.PIPER_LENGTH_SCALE),
        "--noise_scale",
        str(config.PIPER_NOISE_SCALE),
        "--noise_w",
        str(config.PIPER_NOISE_W),
    ]
    speaker = config.PIPER_SPEAKER
    if speaker:
        cmd += ["--speaker", speaker]

    try:
        subprocess.run(cmd, input=text.encode("utf-8"), check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Piper synthesis failed: {exc.stderr.decode(errors='ignore')}") from exc

    try:
        pygame.mixer.music.load(tmp)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
        pygame.mixer.music.stop()
        with suppress(Exception):
            pygame.mixer.music.unload()
    finally:
        with suppress(FileNotFoundError):
            os.remove(tmp)


async def _speak_xtts(text: str, profile: dict):
    """Generate speech with Coqui XTTS v2; blocking synthesis inside async wrapper."""
    global XTTS_MODEL
    if XTTS_MODEL is None:
        device = _choose_device()
        _patch_synthesizer_for_device(device)
        from TTS.api import TTS

        # Force torchaudio to avoid torchcodec; use soundfile backend. Suppress noisy warnings.
        with suppress(Exception):
            quiet = io.StringIO()
            with redirect_stdout(quiet), redirect_stderr(quiet):
                torchaudio.set_audio_backend("soundfile")

        if XttsConfig is not None:
            with suppress(Exception):
                add_safe_globals([XttsConfig])
        if XttsAudioConfig is not None:
            with suppress(Exception):
                add_safe_globals([XttsAudioConfig])
        if XttsArgs is not None:
            with suppress(Exception):
                add_safe_globals([XttsArgs])
        if BaseDatasetConfig is not None:
            with suppress(Exception):
                add_safe_globals([BaseDatasetConfig])

        XTTS_MODEL = TTS(model_name=config.XTTS_MODEL_ID, progress_bar=False, gpu=False)
        _maybe_move_xtts_to_device(XTTS_MODEL, device)

    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        kwargs = {"text": text, "file_path": tmp, "language": config.XTTS_LANGUAGE}
        speaker = _select_xtts_speaker(profile)
        if speaker:
            kwargs["speaker_wav"] = speaker
            speaker_provided = True
        else:
            preset = config.XTTS_SPEAKER or _first_xtts_speaker()
            speaker_provided = bool(preset)
            kwargs["speaker"] = preset
        _ensure_speaker_required(speaker_provided)
        XTTS_MODEL.tts_to_file(**kwargs)

        pygame.mixer.music.load(tmp)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
        pygame.mixer.music.stop()
        with suppress(Exception):
            pygame.mixer.music.unload()
    finally:
        with suppress(FileNotFoundError):
            os.remove(tmp)


def _select_xtts_speaker(profile: dict) -> str | None:
    """Select an XTTS speaker wav based on profile name (order-based)."""
    if config.XTTS_SPEAKER_WAVS:
        profile_names = [p["name"] for p in config.VOICE_PROFILES]
        try:
            idx = profile_names.index(profile.get("name", "base"))
        except ValueError:
            idx = 0
        if idx < len(config.XTTS_SPEAKER_WAVS):
            return config.XTTS_SPEAKER_WAVS[idx]
    if config.XTTS_SPEAKER_WAV:
        return config.XTTS_SPEAKER_WAV
    # Fallback to local sample if present
    default_local = os.path.join("data", "Lois.wav")
    if os.path.isfile(default_local):
        return default_local
    return None


def _first_xtts_speaker() -> str | None:
    with suppress(Exception):
        speaker_manager = getattr(XTTS_MODEL, "speaker_manager", None)
        if speaker_manager:
            names = getattr(speaker_manager, "speaker_names", None)
            if names and len(names) > 0:
                return names[0]
    with suppress(Exception):
        available = getattr(XTTS_MODEL, "speakers", None)
        if available and len(available) > 0:
            return available[0]
    return None


def _choose_device() -> str:
    env_override = os.getenv("XTTS_DEVICE")
    if env_override:
        return env_override
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _choose_openvoice_device() -> str:
    if config.OPENVOICE_DEVICE:
        return config.OPENVOICE_DEVICE
    # OpenVoice code expects cpu/cuda; default to cpu unless user explicitly set cuda.
    return "cpu"


def _patch_synthesizer_for_device(device: str):
    """Monkey-patch Coqui Synthesizer to respect an arbitrary torch device."""
    global _PATCHED_SYNTH_DEVICE
    if _PATCHED_SYNTH_DEVICE == device:
        return
    from TTS.utils import synthesizer as synth_mod

    OriginalSynth = synth_mod.Synthesizer

    class DeviceAwareSynthesizer(OriginalSynth):
        def __init__(self, *args, **kwargs):
            target = torch.device(device)
            # Only allow CUDA during init when explicitly on cuda.
            use_cuda = kwargs.pop("use_cuda", False) and target.type == "cuda"
            super().__init__(*args, use_cuda=use_cuda, **kwargs)
            self._target_device = target
            self._move_to_device()

        def _move_to_device(self):
            dev = getattr(self, "_target_device", torch.device("cpu"))
            for name in ["tts_model", "vocoder_model", "vc_model", "glow_model"]:
                m = getattr(self, name, None)
                if m is None:
                    continue
                with suppress(Exception):
                    m.to(dev)
            with suppress(Exception):
                self.device = dev
            if dev.type != "cuda":
                with suppress(Exception):
                    self.use_cuda = False

    synth_mod.Synthesizer = DeviceAwareSynthesizer
    _PATCHED_SYNTH_DEVICE = device


def _maybe_move_xtts_to_device(model, device: str):
    dev = torch.device(device)
    with suppress(Exception):
        synth = getattr(model, "synthesizer", None)
        if synth is None:
            return
        for name in ["tts_model", "vocoder_model", "vc_model", "glow_model"]:
            m = getattr(synth, name, None)
            if m is None:
                continue
            with suppress(Exception):
                m.to(dev)
        with suppress(Exception):
            synth.device = dev
        if dev.type != "cuda":
            with suppress(Exception):
                synth.use_cuda = False


async def _speak_openvoice(text: str, profile: dict):
    """Generate speech with OpenVoice tone-color conversion."""
    cache = _OPENVOICE_CACHE
    if not cache:
        _load_openvoice_models()
    base_speaker = cache["base_speaker"]
    converter = cache["converter"]
    source_se = cache["source_se"]
    device = cache["device"]
    speaker_name = _select_openvoice_speaker(profile)
    ref = _resolve_openvoice_ref(profile)
    if not os.path.isfile(ref):
        raise RuntimeError(f"OpenVoice reference file not found: {ref}")

    quiet = io.StringIO()
    t0 = time.perf_counter()
    with redirect_stdout(quiet), redirect_stderr(quiet):
        target_se, _ = cache["se_extractor"].get_se(ref, converter, target_dir="processed", vad=True)
    t_get_se = time.perf_counter()

    fd_base, tmp_base = tempfile.mkstemp(suffix=".wav")
    os.close(fd_base)
    fd_out, tmp_out = tempfile.mkstemp(suffix=".wav")
    os.close(fd_out)
    try:
        with redirect_stdout(quiet), redirect_stderr(quiet):
            base_speaker.tts(text, tmp_base, speaker=speaker_name, language="English")
        t_tts = time.perf_counter()
        with redirect_stdout(quiet), redirect_stderr(quiet):
            converter.convert(
                audio_src_path=tmp_base,
                src_se=source_se,
                tgt_se=target_se,
                output_path=tmp_out,
                tau=config.OPENVOICE_TAU,
            )
        t_convert = time.perf_counter()

        pygame.mixer.music.load(tmp_out)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
        pygame.mixer.music.stop()
        with suppress(Exception):
            pygame.mixer.music.unload()
        t_playback = time.perf_counter()
        if config.OPENVOICE_TRACE:
            print(
                "[openvoice timings] "
                f"get_se: {t_get_se - t0:.2f}s, "
                f"tts: {t_tts - t_get_se:.2f}s, "
                f"convert: {t_convert - t_tts:.2f}s, "
                f"playback: {t_playback - t_convert:.2f}s"
            )
    finally:
        with suppress(FileNotFoundError):
            os.remove(tmp_base)
        with suppress(FileNotFoundError):
            os.remove(tmp_out)


def _load_openvoice_models():
    """Lazy-load OpenVoice models from local checkout."""
    root = config.OPENVOICE_ROOT
    if not os.path.isdir(root):
        raise RuntimeError(f"OpenVoice root not found: {root}")
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from openvoice.api import BaseSpeakerTTS, ToneColorConverter
        from openvoice import se_extractor
    except Exception as exc:  # pragma: no cover - optional
        raise RuntimeError(f"Failed to import OpenVoice; ensure it is installed in this environment. {exc}") from exc

    device = _choose_openvoice_device()
    en_base = os.path.join(root, "checkpoints", "base_speakers", "EN")
    converter_root = os.path.join(root, "checkpoints", "converter")
    for path in [en_base, converter_root]:
        if not os.path.isdir(path):
            raise RuntimeError(f"OpenVoice checkpoints missing at {path}")

    base_speaker = BaseSpeakerTTS(f"{en_base}/config.json", device=device)
    base_speaker.load_ckpt(f"{en_base}/checkpoint.pth")

    converter = ToneColorConverter(f"{converter_root}/config.json", device=device)
    converter.load_ckpt(f"{converter_root}/checkpoint.pth")

    source_se = torch.load(f"{en_base}/en_default_se.pth").to(device)

    _OPENVOICE_CACHE.update(
        {
            "base_speaker": base_speaker,
            "converter": converter,
            "source_se": source_se,
            "device": device,
            "se_extractor": se_extractor,
        }
    )


def _resolve_openvoice_ref(profile: dict) -> str:
    # If user provided explicit ref, use it; else try XTTS speaker wav for convenience, else fallback sample.
    if config.OPENVOICE_REF_WAV:
        return config.OPENVOICE_REF_WAV
    wav = _select_xtts_speaker(profile)
    if wav:
        return wav
    default_local = os.path.join("data", "Lois.wav")
    return default_local


def _select_openvoice_speaker(profile: dict) -> str:
    """Map our profile names to OpenVoice speaker keys (config.json)."""
    if config.OPENVOICE_SPEAKER:
        return config.OPENVOICE_SPEAKER
    name = profile.get("name", "base")
    mapping = {
        "bright": "cheerful",
        "enthusiastic": "cheerful",
        "casual": "friendly",
        "romantic": "friendly",
        "evil": "angry",
        "whisper": "whispering",
    }
    return mapping.get(name, "default")


def record_until_silence() -> str | None:
    """
    Record audio until voice activity stops.

    Returns a temp wav file path or None if nothing captured.
    """
    print("   Listening (voice-activated)...")
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    buffer = []
    silence_frames = int(config.SILENCE_S * config.SAMPLE_RATE / config.FRAME_SIZE)
    max_frames = int(config.MAX_DURATION_S * config.SAMPLE_RATE / config.FRAME_SIZE)
    speech_started = False
    trailing_silence = 0

    def callback(indata, frames, time, status):  # noqa: ANN001
        nonlocal speech_started, trailing_silence
        if status:
            print(f"   [audio warning] {status}", flush=True)

        mono = indata[:, 0]
        rms = np.sqrt(np.mean(mono ** 2))
        buffer.append(mono.copy())

        if rms > config.VAD_RMS:
            speech_started = True
            trailing_silence = 0
        else:
            if speech_started:
                trailing_silence += 1

    with sd.InputStream(
        channels=1,
        samplerate=config.SAMPLE_RATE,
        blocksize=config.FRAME_SIZE,
        callback=callback,
    ):
        while True:
            sd.sleep(50)
            total_frames = len(buffer)
            if total_frames >= max_frames:
                break
            if speech_started and trailing_silence >= silence_frames and total_frames > 0:
                break
            if total_frames * config.FRAME_SIZE / config.SAMPLE_RATE >= config.MAX_DURATION_S:
                break

    duration = len(buffer) * config.FRAME_SIZE / config.SAMPLE_RATE
    if not speech_started or not buffer or duration < config.MIN_SPEECH_S:
        with suppress(FileNotFoundError):
            os.remove(path)
        print("   (Heard silence - please try again.)")
        return None

    audio = np.concatenate(buffer, axis=0)
    sf.write(path, audio, config.SAMPLE_RATE)
    return path
