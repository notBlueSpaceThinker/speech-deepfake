import edge_tts
from pathlib import Path

def generate_base_audio(text: str) -> None:
    VOICE_MALE = "en-US-RyanNeural"
    VOICE_FEMALE = "en-US-AriaNeural"
