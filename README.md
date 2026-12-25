# Voice Timbre Mixer (`Silero TTS` + `OpenVoice v2` + `Whisper`)

Учебный проект по синтезу новых уникальных голосов без записи дикторов через смешивание эмбеддингов тембра с автоматической оценкой разборчивости речи через ASR и интерактивным демо на Streamlit.

📓 **Основной ноутбук с экспериментами и оценкой качества:** [`notebooks/examples.ipynb`](notebooks/examples.ipynb)

## Проблематика

Создание нового голоса для озвучки обычно требует привлечения актёра и студийной записи. Вместо этого можно извлекать векторы тембра из уже существующих записей, смешивать их с заданным весом $\alpha \in [0, 1]$ и переносить полученный гибридный тембр на речь базового TTS.

## Архитектура

```text
Текст ──► normalize_for_tts ──► Silero TTS v4 ──► base.wav (48 kHz)
                                                       │
Voice 1 ──► OpenVoice extract_se ──► se_1 ──┐          ▼
                                            ├──► LERP / SLERP(α) ──► OpenVoice convert ──► hybrid.wav (22.05 kHz)
Voice 2 ──► OpenVoice extract_se ──► se_2 ──┘                                                   │
                                                                                                ▼
                                                                           faster-whisper (16 kHz) + jiwer
                                                                           WER / CER / S / D / I + Speaker Similarity
```

## Стек

- **TTS:** Silero TTS v4 (`v4_ru.pt`, локальный инференс)
- **Voice Conversion / Timbre Extraction:** OpenVoice v2 (`ToneColorConverter`)
- **ASR & Metrics:** `faster-whisper` (`small`), `jiwer` (WER / CER / alignment), `num2words`, `librosa`, `soundfile`
- **Config & UI:** `pydantic-settings` + YAML, `streamlit`, `pandas`, `matplotlib`

## Установка и запуск

```bash
uv sync
uv pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
```

Веса `Silero v4_ru.pt`, `OpenVoice v2` (HuggingFace) и `faster-whisper small` скачиваются автоматически в `models/` при первом запуске.

### Запуск интерактивного демо (Streamlit)

```bash
uv run streamlit run app.py
```

### Ноутбук с экспериментами

Основной воспроизводимый ноутбук с загрузкой данных, проверкой аудио, оценкой ASR (`WER` / `CER`), экспериментами и дизайном MOS-опроса находится здесь: [`notebooks/examples.ipynb`](notebooks/examples.ipynb).

### Проверка кода (Ruff)

```bash
uv run python scripts/ruff_check.py
```
