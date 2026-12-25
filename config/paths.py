from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
SCRIPTS_DIR = PROJECT_DIR / "scripts"
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
CONFIG_DIR = PROJECT_DIR / "config"

CONFIG_YAML_PATH = CONFIG_DIR / "config.yaml"
SILERO_MODEL_PATH = MODELS_DIR / "silero" / "v4_ru.pt"

OPENVOICE_DIR = MODELS_DIR / "openvoice"
OPENVOICE_CONVERTER_DIR = OPENVOICE_DIR / "checkpoints_v2" / "converter"
OPENVOICE_CONVERTER_CONFIG = OPENVOICE_CONVERTER_DIR / "config.json"
OPENVOICE_CONVERTER_CKPT = OPENVOICE_CONVERTER_DIR / "checkpoint.pth"

WHISPER_DIR = MODELS_DIR / "whisper"

EMBEDDINGS_DIR = DATA_DIR / "interim" / "embeddings"
