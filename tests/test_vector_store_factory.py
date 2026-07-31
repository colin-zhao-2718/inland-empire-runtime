from unittest.mock import MagicMock

from inland_empire.memory import vector_store
from inland_empire.persistence import runtime_store


def test_create_memory_store_uses_chroma_when_runtime_is_local(monkeypatch):
    monkeypatch.setattr(runtime_store, "vector_backend_name", lambda: "chroma")
    chroma_cls = MagicMock()
    monkeypatch.setattr(vector_store, "ChromaMemoryStore", chroma_cls)

    store = vector_store.create_memory_store()

    assert store is chroma_cls.return_value


def test_create_memory_store_falls_back_to_chroma_in_auto_mode(monkeypatch):
    monkeypatch.setattr(runtime_store, "vector_backend_name", lambda: "pgvector")
    monkeypatch.setattr(runtime_store, "configured_backend", lambda: "auto")

    class BrokenPgVectorStore:
        def __init__(self):
            raise RuntimeError("offline")

    chroma_cls = MagicMock()
    monkeypatch.setattr(vector_store, "PgVectorMemoryStore", BrokenPgVectorStore)
    monkeypatch.setattr(vector_store, "ChromaMemoryStore", chroma_cls)

    store = vector_store.create_memory_store()

    assert store is chroma_cls.return_value


def test_create_memory_store_raises_when_explicit_postgres_unavailable(monkeypatch):
    monkeypatch.setattr(runtime_store, "vector_backend_name", lambda: "pgvector")
    monkeypatch.setattr(runtime_store, "configured_backend", lambda: "postgres")

    class BrokenPgVectorStore:
        def __init__(self):
            raise RuntimeError("offline")

    monkeypatch.setattr(vector_store, "PgVectorMemoryStore", BrokenPgVectorStore)

    try:
        vector_store.create_memory_store()
    except RuntimeError as exc:
        assert str(exc) == "offline"
    else:
        raise AssertionError("explicit postgres should fail instead of falling back")
