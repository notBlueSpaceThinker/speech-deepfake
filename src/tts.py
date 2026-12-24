from functools import lru_cache
from pathlib import Path

import soundfile as sf
import torch

from config.paths import SILERO_MODEL_PATH
from config.settings import settings


@lru_cache(maxsize=1)
def load_silero_model():
    SILERO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SILERO_MODEL_PATH.is_file():
        torch.hub.download_url_to_file(settings.silero_tts.model_url, str(SILERO_MODEL_PATH))

    model = torch.package.PackageImporter(str(SILERO_MODEL_PATH)).load_pickle("tts_models", "model")
    model.to(torch.device(settings.device))
    return model


def generate_base_audio(text: str, voice: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_silero_model()
    audio = model.apply_tts(
        text=text,
        speaker=voice,
        sample_rate=settings.silero_tts.sample_rate,
    )
    sf.write(out_path, audio.cpu().numpy(), settings.silero_tts.sample_rate)
    return out_path

