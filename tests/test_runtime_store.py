import pytest

from inland_empire.persistence import runtime_store
from inland_empire.persistence.runtime_store import RuntimeStoreConfigurationError


def test_runtime_store_defaults_to_sqlite(monkeypatch):
    monkeypatch.delenv("DATABASE_BACKEND", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.setattr(runtime_store, "POSTGRES_URL", "")
    runtime_store.reset_backend_cache()

    assert runtime_store.configured_backend() == "auto"
    assert runtime_store.selected_backend() == "sqlite"
    assert runtime_store.runtime_backend_name() == "sqlite"
    assert runtime_store.vector_backend_name() == "chroma"
    assert runtime_store.get_store().__name__.endswith("sqlite_store")


def test_runtime_store_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "mysql")
    runtime_store.reset_backend_cache()

    with pytest.raises(RuntimeStoreConfigurationError, match="Unsupported"):
        runtime_store.get_store()


def test_runtime_store_requires_postgres_url_when_selected(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.setattr(runtime_store, "POSTGRES_URL", "")
    runtime_store.reset_backend_cache()

    with pytest.raises(RuntimeStoreConfigurationError, match="Postgres is unavailable"):
        runtime_store.get_store()


def test_runtime_store_auto_falls_back_to_sqlite_when_postgres_missing(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "auto")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.setattr(runtime_store, "POSTGRES_URL", "")
    runtime_store.reset_backend_cache()

    assert runtime_store.get_store().__name__.endswith("sqlite_store")
    assert runtime_store.runtime_backend_name() == "sqlite"
    assert runtime_store.vector_backend_name() == "chroma"
    assert runtime_store.postgres_unavailable_reason() == "missing_postgres_url"
