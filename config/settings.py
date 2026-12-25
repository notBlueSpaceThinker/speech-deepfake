from functools import lru_cache

import torch
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource

from config.paths import CONFIG_YAML_PATH


class SileroTTSConfig(BaseModel):
    model_url: str
    sample_rate: int
    male_voice: str
    female_voice: str
    phrase: str


class OpenVoiceConfig(BaseModel):
    config_url: str
    checkpoint_url: str
    sample_rate: int
    tau: float


class WhisperConfig(BaseModel):
    model_size: str
    language: str
    compute_type: str
    sample_rate: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(yaml_file=CONFIG_YAML_PATH)

    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    silero_tts: SileroTTSConfig
    openvoice: OpenVoiceConfig
    whisper: WhisperConfig

    @classmethod
    def settings_customise_sources(cls, settings_cls, **kwargs):
        return (YamlConfigSettingsSource(settings_cls),)


@lru_cache
def load_settings() -> Settings:
    return Settings()


settings = load_settings()
