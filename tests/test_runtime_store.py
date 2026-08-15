import pytest

from inland_empire.persistence import runtime_store
from inland_empire.persistence.runtime_store import RuntimeStoreConfigurationError


def test_runtime_store_defaults_to_sqlite(monkeypatch):
    monkeypatch.delenv("DATABASE_BACKEND", raising=False)
    assert runtime_store.configured_backend() == "auto"
    assert runtime_store.active_backend() == "sqlite"
    assert runtime_store.runtime_backend_name() == "sqlite"
    assert runtime_store.vector_backend_name() == "chroma"
    assert runtime_store.get_store().__name__ == "inland_empire.persistence.sqlite"


def test_runtime_store_accepts_explicit_sqlite(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "sqlite")
    assert runtime_store.configured_backend() == "sqlite"
    assert runtime_store.get_store().__name__ == "inland_empire.persistence.sqlite"


def test_runtime_store_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "mysql")
    with pytest.raises(RuntimeStoreConfigurationError, match="Unsupported"):
        runtime_store.get_store()


def test_runtime_store_rejects_removed_postgres_backend(monkeypatch):
    # The Postgres backend was removed (local-first decision) — requesting it
    # fails loudly instead of silently routing to SQLite.
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    with pytest.raises(RuntimeStoreConfigurationError, match="removed"):
        runtime_store.get_store()


# ---------------------------------------------------------------------------
# Chat history window tie-break: created_at is second-precision, so several
# messages share a timestamp; ORDER BY created_at, id must select the NEWEST
# n rows rather than a timestamp-tied arbitrary slice.
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    from inland_empire.persistence import runtime_store as database
    from tests.path_helpers import build_runtime_test_paths

    db_path = build_runtime_test_paths(
        tmp_path, db_name="test_runtime_store.db"
    ).runtime_db
    monkeypatch.setattr(
        "inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path)
    )
    database.init_db()
    return database


def test_chat_history_tie_break_selects_latest_window(isolated_db):
    user_id = isolated_db.create_user("tiebreak_persona", "hash")

    from inland_empire.persistence.sqlite.connection import get_db

    with get_db() as conn:
        for i in range(12):
            conn.execute(
                "INSERT INTO chat_messages (user_id, role, content, created_at) "
                "VALUES (?, 'user', ?, '2026-01-01 00:00:00')",
                (user_id, f"msg-{i}"),
            )
        conn.commit()

    latest = isolated_db.get_chat_history(user_id, limit=8, order="DESC")
    ids = [row["id"] for row in latest]
    assert len(ids) == 8
    # all 12 rows share the same created_at; the id tie-break must pick the
    # NEWEST 8 (ids 5..12), not an arbitrary timestamp-tied slice
    assert ids == list(range(12, 4, -1))
