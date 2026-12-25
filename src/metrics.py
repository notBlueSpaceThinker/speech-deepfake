import re
from functools import lru_cache
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from num2words import num2words

from config.paths import WHISPER_DIR
from config.settings import settings
from src.mixer import extract_se


def _replace_numbers(text: str) -> str:
    return re.sub(r"\d+", lambda match: num2words(int(match.group()), lang="ru"), text)


def normalize_for_tts(text: str) -> str:
    text = _replace_numbers(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_asr(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = _replace_numbers(text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def inspect_audio(audio_path: Path | str) -> dict:
    path = Path(audio_path)
    audio_info = sf.info(str(path))
    audio_data, _ = sf.read(str(path), always_2d=True)
    peak_amplitude = float(np.max(np.abs(audio_data))) if audio_data.size > 0 else 0.0
    return {
        "path": str(path),
        "sample_rate": audio_info.samplerate,
        "channels": audio_info.channels,
        "duration_sec": round(audio_info.duration, 3),
        "peak_amplitude": round(peak_amplitude, 4),
        "is_empty": audio_data.size == 0 or peak_amplitude == 0.0,
    }


def prepare_audio_for_asr(audio_path: Path | str, out_path: Path | None = None) -> np.ndarray:
    sample_rate = settings.whisper.sample_rate
    audio, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, audio, sample_rate)
    return audio


@lru_cache(maxsize=1)
def load_whisper() -> WhisperModel:
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        settings.whisper.model_size,
        device=settings.device,
        compute_type=settings.whisper.compute_type,
        download_root=str(WHISPER_DIR),
    )


def transcribe(audio_path: Path | str) -> str:
    audio = prepare_audio_for_asr(audio_path)
    segments, _ = load_whisper().transcribe(audio, language=settings.whisper.language)
    return " ".join(segment.text.strip() for segment in segments).strip()


def compute_asr_metrics(reference_text: str, hypothesis_text: str) -> dict:
    normalized_reference = normalize_for_asr(reference_text)
    normalized_hypothesis = normalize_for_asr(hypothesis_text)

    word_metrics = jiwer.process_words(normalized_reference, normalized_hypothesis)
    return {
        "wer": word_metrics.wer,
        "cer": jiwer.cer(normalized_reference, normalized_hypothesis),
        "substitutions": word_metrics.substitutions,
        "deletions": word_metrics.deletions,
        "insertions": word_metrics.insertions,
        "hits": word_metrics.hits,
        "alignment": jiwer.visualize_alignment(word_metrics),
    }


def evaluate_sample(audio_path: Path | str, reference_text: str) -> dict:
    hypothesis_text = transcribe(audio_path)
    metrics = compute_asr_metrics(reference_text, hypothesis_text)
    return {
        "reference_text": reference_text,
        "hypothesis_text": hypothesis_text,
        "normalized_reference": normalize_for_asr(reference_text),
        "normalized_hypothesis": normalize_for_asr(hypothesis_text),
        **metrics,
    }


def speaker_similarity(audio_path_a: Path | str, audio_path_b: Path | str) -> float:
    embedding_a = extract_se(audio_path_a).flatten()
    embedding_b = extract_se(audio_path_b).flatten()
    return float(torch.nn.functional.cosine_similarity(embedding_a, embedding_b, dim=0).item())
