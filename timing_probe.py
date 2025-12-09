"""
Run a single turn and print timing breakdowns.

Usage examples:
  python timing_probe.py --mode type --text "hello"
  python timing_probe.py --mode speak      # voice-activated capture
  python timing_probe.py --mode type       # will prompt for text
  python timing_probe.py --mute            # skip TTS to measure only ASR/LLM
"""

import argparse
import asyncio
import time

from avatar.load_env import load_env

# Load environment early so config sees overrides.
load_env()

from avatar import asr, audio, chat


def run_once(mode: str, text: str | None, mute: bool) -> None:
    # Init
    load_env()
    audio.init_audio()
    if mode == "speak":
        asr.init_asr()

    history: list[dict[str, str]] = []

    t0 = time.perf_counter()

    if mode == "speak":
        audio_path = audio.record_until_silence()
        t_capture = time.perf_counter()
        if not audio_path:
            print("No audio captured.")
            return
        user_text = asr.transcribe(audio_path)
        t_asr = time.perf_counter()
    else:
        user_text = text or input("You (type): ").strip()
        t_capture = time.perf_counter()
        t_asr = t_capture

    if not user_text:
        print("Empty input; aborting.")
        return

    print(f"You: {user_text}")
    reply = chat.chat(user_text, history)
    t_llm = time.perf_counter()
    print(f"Assistant: {reply}")

    if not mute:
        profile_hint = audio.select_profile(user_text)
        profile_used = profile_hint  # for printing
        engine = audio.config.TTS_ENGINE
        if engine == "openvoice":
            speaker = (
                audio._select_openvoice_speaker(profile_hint)  # type: ignore[attr-defined]
                if hasattr(audio, "_select_openvoice_speaker")
                else None
            )
            print(f"[tts] engine={engine}, profile={profile_hint.get('name','unknown')} (speaker={speaker or 'default'})")
        else:
            voice = profile_hint.get("voice") or profile_hint.get("name", "unknown")
            print(f"[tts] engine={engine}, profile={profile_hint.get('name', 'unknown')} ({voice})")
            if engine == "piper":
                print(f"[tts] piper model={audio.config.PIPER_MODEL_PATH}")
        asyncio.run(audio.speak(reply, profile_hint=profile_hint))
    t_tts = time.perf_counter()

    print(
        "timings (s) | "
        f"capture: {t_capture - t0:.2f}, "
        f"asr: {t_asr - t_capture:.2f}, "
        f"llm: {t_llm - t_asr:.2f}, "
        f"tts: {t_tts - t_llm:.2f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-turn timing probe for the avatar.")
    parser.add_argument("--mode", choices=["speak", "type"], default="type", help="Input mode.")
    parser.add_argument("--text", help="Text to send in type mode (if omitted, prompts).")
    parser.add_argument("--mute", action="store_true", help="Skip TTS playback.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_once(args.mode, args.text, args.mute)
