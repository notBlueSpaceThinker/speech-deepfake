from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
SCRIPTS_DIR = PROJECT_DIR / "scripts"
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
CONFIG_DIR = PROJECT_DIR / "config"

CONFIG_YAML_PATH = CONFIG_DIR / "config.yaml"
SILERO_MODEL_PATH = MODELS_DIR / "silero" / "v4_ru.pt"
