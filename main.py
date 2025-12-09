import asyncio
import os
from contextlib import suppress

from avatar.load_env import load_env

# Load env early so config sees overrides.
load_env()

from avatar import asr, audio, chat


def choose_input_mode() -> str:
    """Ask user to pick speak or type input."""
    while True:
        choice = input("Input mode: (s)peak / (t)ype? [s]: ").strip().lower()
        if choice in ("", "s", "speak"):
            return "speak"
        if choice in ("t", "type"):
            return "type"
        print("Please enter 's' for speak or 't' for type.")


def init(mode: str):
    # Always init audio for TTS playback.
    audio.init_audio()
    if mode == "speak":
        asr.init_asr()


def main():
    load_env()
    try:
        mode = choose_input_mode()
        init(mode)
    except Exception as exc:
        print(f"Startup failed: {exc}")
        return

    print("Virtual assistant ready - speak naturally" if mode == "speak" else "Virtual assistant ready - type your message")
    history = []
    try:
        while True:
            if mode == "speak":
                audio_path = audio.record_until_silence()
                if not audio_path:
                    continue

                try:
                    user_text = asr.transcribe(audio_path)
                finally:
                    with suppress(FileNotFoundError):
                        os.remove(audio_path)

                if not user_text:
                    print("   (No speech recognized - please try again.)")
                    continue
            else:
                user_text = input("You (type): ").strip()
                if not user_text:
                    continue

            print(f"You: {user_text}")
            print("Assistant is thinking...")
            reply = chat.chat(user_text, history)
            print(f"Assistant: {reply}")
            print("Speaking...")
            profile_hint = audio.select_profile(user_text)
            asyncio.run(audio.speak(reply, profile_hint=profile_hint))
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
