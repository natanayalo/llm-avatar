# lois.py — instant Lois with your Lois.wav
import asyncio, re, tempfile, os, pygame, torch
from TTS.api import TTS

pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)

print("Loading XTTS + Lois voice (8 seconds first time)...")
xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=torch.cuda.is_available())

async def lois_voice(text):
    chunks = re.split(r'(?<=[.!?])\s+', text)
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk: continue
        
        chunk = chunk.replace("!", " ahh~!").replace("?", " unh~?").replace(".", " mmm~.")
        
        fd, path = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        try:
            xtts.tts_to_file(
                text=chunk,
                speaker_wav="data/Lois.wav",   # ← your Lois clone
                language="en",
                file_path=path,
                speed=0.92
            )
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.05)
        finally:
            try: os.remove(path)
            except: pass
        await asyncio.sleep(0.18)  # breath

asyncio.run(lois_voice(""))
