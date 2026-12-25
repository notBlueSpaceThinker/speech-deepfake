from pathlib import Path

import streamlit as st

from config.paths import DATA_DIR
from config.settings import settings
from src import metrics, mixer, tts

DEMO_DIR = DATA_DIR / "demo_cache"
REFS_DIR = DATA_DIR / "raw" / "references"

st.set_page_config(page_title="Voice Timbre Mixer", layout="wide")

st.title("Смешивание тембров голоса")


def _save_uploaded(uploaded_file, target_name: str) -> Path:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix or ".wav"
    out_path = DEMO_DIR / f"{target_name}{suffix}"
    out_path.write_bytes(uploaded_file.getvalue())
    return out_path


def _pick_voice(
    label: str, key_prefix: str, preset_files: list[Path], default_idx: int
) -> Path | None:
    st.subheader(label)
    uploaded = st.file_uploader(
        "Загрузить свой аудиофайл (.wav / .mp3)",
        type=["wav", "mp3"],
        key=f"{key_prefix}_upload",
    )
    if uploaded is not None:
        voice_path = _save_uploaded(uploaded, key_prefix)
        st.audio(uploaded.getvalue())
        return voice_path

    if preset_files:
        names = [p.name for p in preset_files]
        selected_name = st.selectbox(
            "Или выбрать готовый референс из data/raw/references/",
            names,
            index=min(default_idx, len(names) - 1),
            key=f"{key_prefix}_preset",
        )
        voice_path = REFS_DIR / selected_name
        st.audio(str(voice_path))
        return voice_path

    st.info("Загрузите аудиофайл (.wav или .mp3) длиной 5–15 секунд.")
    return None


preset_wavs = sorted(REFS_DIR.glob("*.wav")) if REFS_DIR.is_dir() else []

col_left, col_right = st.columns(2)
with col_left:
    voice_1_path = _pick_voice("Голос 1", "voice_1", preset_wavs, default_idx=0)
with col_right:
    voice_2_path = _pick_voice(
        "Голос 2",
        "voice_2",
        preset_wavs,
        default_idx=min(3, max(len(preset_wavs) - 1, 0)),
    )

st.divider()

text_input = st.text_area(
    "Текст для озвучки",
    value=settings.silero_tts.phrase,
    height=90,
)

ctrl_1, ctrl_2, ctrl_3 = st.columns(3)
with ctrl_1:
    base_voice = st.selectbox(
        "Базовый диктор Silero TTS",
        options=[settings.silero_tts.male_voice, settings.silero_tts.female_voice],
        format_func=lambda v: (
            f"{v} (мужской)" if v == settings.silero_tts.male_voice else f"{v} (женский)"
        ),
    )
with ctrl_2:
    method = st.radio(
        "Метод интерполяции тембра",
        options=["lerp", "slerp"],
        format_func=lambda m: "LERP (линейная)" if m == "lerp" else "SLERP (сферическая)",
        horizontal=True,
    )
with ctrl_3:
    alpha = st.slider(
        "Коэффициент смешивания α (0 = Голос 1, 1 = Голос 2)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
    )

run_asr = st.checkbox("Оценить разборчивость через Whisper (WER / CER)", value=True)

if st.button("Сгенерировать гибридный голос", type="primary", use_container_width=True):
    if voice_1_path is None or voice_2_path is None:
        st.error("Выберите или загрузите оба референсных голоса.")
    elif not text_input.strip():
        st.error("Введите текст для озвучки.")
    else:
        normalized_text = metrics.normalize_for_tts(text_input)
        base_wav_path = DEMO_DIR / "base_silero.wav"
        mixed_wav_path = DEMO_DIR / f"hybrid_{method}_a{alpha:.2f}.wav"

        with st.spinner("1/3 Синтез базовой речи (Silero TTS)..."):
            tts.generate_base_audio(normalized_text, base_voice, base_wav_path)

        with st.spinner(
            f"2/3 Смешивание тембров ({method.upper()}, α={alpha:.2f}) через OpenVoice v2..."
        ):
            mixer.mix_voices(
                base_wav=base_wav_path,
                voice_1=voice_1_path,
                voice_2=voice_2_path,
                out_path=mixed_wav_path,
                alpha=alpha,
                method=method,
            )

        with st.spinner("3/3 Расчёт метрик качества..."):
            sim_1 = metrics.speaker_similarity(mixed_wav_path, voice_1_path)
            sim_2 = metrics.speaker_similarity(mixed_wav_path, voice_2_path)
            asr_res = metrics.evaluate_sample(mixed_wav_path, text_input) if run_asr else None

        st.success("Готово!")
        if normalized_text != text_input.strip():
            st.caption(f"Текст после нормализации для TTS: «{normalized_text}»")

        out_left, out_right = st.columns(2)
        with out_left:
            st.markdown("**Базовый Silero (до переноса тембра)**")
            st.audio(str(base_wav_path))
        with out_right:
            st.markdown(f"**Гибридный голос ({method.upper()}, α = {alpha:.2f})**")
            st.audio(str(mixed_wav_path))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Сходство с Голосом 1", f"{sim_1:.3f}")
        m2.metric("Сходство с Голосом 2", f"{sim_2:.3f}")
        if asr_res is not None:
            m3.metric("WER", f"{asr_res['wer'] * 100:.1f}%")
            m4.metric("CER", f"{asr_res['cer'] * 100:.1f}%")
            st.markdown(f"**Распознано Whisper:** {asr_res['hypothesis_text']}")
            if asr_res["wer"] > 0:
                st.code(asr_res["alignment"], language="text")
