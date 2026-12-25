from functools import lru_cache
from pathlib import Path

import torch

from config.paths import OPENVOICE_CONVERTER_CKPT, OPENVOICE_CONVERTER_CONFIG
from config.settings import settings
from src._compat import ToneColorConverter


def ensure_openvoice() -> None:
    OPENVOICE_CONVERTER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if not OPENVOICE_CONVERTER_CONFIG.is_file():
        torch.hub.download_url_to_file(
            settings.openvoice.config_url, str(OPENVOICE_CONVERTER_CONFIG)
        )
    if not OPENVOICE_CONVERTER_CKPT.is_file():
        torch.hub.download_url_to_file(
            settings.openvoice.checkpoint_url, str(OPENVOICE_CONVERTER_CKPT)
        )


@lru_cache(maxsize=1)
def load_converter() -> ToneColorConverter:
    ensure_openvoice()
    converter = ToneColorConverter(
        str(OPENVOICE_CONVERTER_CONFIG),
        device=settings.device,
    )
    converter.load_ckpt(str(OPENVOICE_CONVERTER_CKPT))
    return converter


def extract_se(wav_path: Path | str) -> torch.Tensor:
    return load_converter().extract_se([str(wav_path)])


def mix_voices(
    base_wav: Path | str,
    voice_1: Path | str,
    voice_2: Path | str,
    out_path: Path,
    alpha: float = 0.5,
) -> Path:
    se_base = extract_se(base_wav)
    se_1 = extract_se(voice_1)
    se_2 = extract_se(voice_2)
    se_mix = (1.0 - alpha) * se_1 + alpha * se_2
    return convert_voice(base_wav, src_se=se_base, tgt_se=se_mix, out_path=out_path)


def convert_voice(
    base_wav: Path | str,
    src_se: torch.Tensor,
    tgt_se: torch.Tensor,
    out_path: Path,
) -> Path:
    converter = load_converter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter.convert(
        audio_src_path=str(base_wav),
        src_se=src_se.to(converter.device),
        tgt_se=tgt_se.to(converter.device),
        output_path=str(out_path),
        tau=settings.openvoice.tau,
    )
    return out_path
