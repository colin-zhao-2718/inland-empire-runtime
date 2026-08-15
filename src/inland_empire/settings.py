import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
SOURCE_DATA_DIR = DATA_DIR / "source_data"
DATABASE_DIR = DATA_DIR / "database"
LOGS_DIR = PROJECT_ROOT / "logs"
ENV_PATH = PROJECT_ROOT / ".env"

DB_PATH = DATABASE_DIR / "inland_empire.db"
CHROMA_PATH = DATABASE_DIR / "chroma"
IMAGES_DIR = SOURCE_DATA_DIR / "images"
THOUGHTS_ENRICHED_JSON = SOURCE_DATA_DIR / "game_thought_definitions.json"
SKILL_DIALOGUES_JSON = SOURCE_DATA_DIR / "skill_dialogues.json"
# DATABASE_BACKEND is read and validated live in
# persistence.runtime_store.configured_backend() — the single reader for that
# env var (decision: no duplicated parsing across modules).
# Runtime timeouts are read live via inland_empire.config getters (single home).
SUPPORTED_BACKENDS = {"auto", "sqlite"}


class RuntimeStoreConfigurationError(RuntimeError):
    """Raised when the storage backend is misconfigured."""


def ensure_backend_on_path() -> None:
    src_dir = str(SRC_DIR)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
