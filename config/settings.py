from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource
from pydantic import BaseModel
from functools import lru_cache
from paths import CONFIG_YAML_PATH

def EdgeTTSConfig(BaseModel):
    male_voice: str = ""
    female_voice: str = ""
    phrase: str = ""

class Settings(BaseSettings):
    model_config = SettingsConfigDict(yaml_file=CONFIG_YAML_PATH)

    edge_tts: EdgeTTSConfig = EdgeTTSConfig()

    @classmethod
    def settings_customise_sources(cls, settings_cls, **kwargs):
        return (YamlConfigSettingsSource(settings_cls),)

@lru_cache
def load_settings() -> Settings:
    return Settings()

settings = load_settings()
