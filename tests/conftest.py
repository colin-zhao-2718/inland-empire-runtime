import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Force SQLite for tests — the sandbox can't reach remote Postgres,
# and tests are designed for local storage.
os.environ.setdefault("DATABASE_BACKEND", "sqlite")
# Tests must run without any local BYOM provider config; provide inert
# defaults so embedding fingerprints and model resolution stay deterministic.
os.environ.setdefault("LLM_EMBEDDING_MODEL", "test-embedding-model")
os.environ.setdefault("LLM_FAST_CHAT_MODEL", "test-fast-model")
os.environ.setdefault("LLM_HEAVY_CHAT_MODEL", "test-heavy-model")
os.environ.setdefault("LLM_API_KEY", "test-key")

TESTS_BOOTSTRAP_PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_BOOTSTRAP_SRC_DIR = TESTS_BOOTSTRAP_PROJECT_ROOT / "src"
if str(TESTS_BOOTSTRAP_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_BOOTSTRAP_PROJECT_ROOT))
if str(TESTS_BOOTSTRAP_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_BOOTSTRAP_SRC_DIR))

from inland_empire.settings import ensure_backend_on_path

ensure_backend_on_path()


@pytest.fixture(scope="session", autouse=True)
def _init_sqlite_schema():
    """Create the SQLite schema once so tests work from a fresh clone.

    Local checkouts may already have an initialized data/database file, but a
    fresh clone has none; init_db() is idempotent (CREATE TABLE IF NOT EXISTS).
    """
    from inland_empire.persistence import runtime_store as database

    database.init_db()
    yield


@pytest.fixture
def mock_db():
    """Mock database operations for tests that do not touch the real store."""
    with (
        patch("inland_empire.persistence.runtime_store.get_user_profile") as mock_get,
        patch("inland_empire.persistence.runtime_store.update_user_profile") as mock_update,
        patch("inland_empire.persistence.runtime_store.get_chat_history") as mock_history,
    ):
        yield {
            "get_user_profile": mock_get,
            "update_user_profile": mock_update,
            "get_chat_history": mock_history,
        }
