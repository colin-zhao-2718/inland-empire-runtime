import os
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
USER_GRAPH_JSON = SOURCE_DATA_DIR / "user_graph.json"
# The Postgres backend was removed (decision 2026-08-14): the runtime is
# local-first (SQLite + Chroma). DATABASE_BACKEND is accepted for
# compatibility ("auto" and "sqlite" both select SQLite); "postgres" raises.
DATABASE_BACKEND = os.getenv("DATABASE_BACKEND", "auto").strip().lower() or "auto"
LLM_HTTP_TIMEOUT_SECONDS = float(os.getenv("LLM_HTTP_TIMEOUT_SECONDS", "20"))
LLM_OPERATION_TIMEOUT_SECONDS = float(
    os.getenv("LLM_OPERATION_TIMEOUT_SECONDS", "25")
)
PLANNER_TIMEOUT_SECONDS = float(os.getenv("PLANNER_TIMEOUT_SECONDS", "30"))
SUPPORTED_BACKENDS = {"auto", "sqlite"}


class RuntimeStoreConfigurationError(RuntimeError):
    """Raised when the storage backend is misconfigured."""


def ensure_backend_on_path() -> None:
    src_dir = str(SRC_DIR)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
