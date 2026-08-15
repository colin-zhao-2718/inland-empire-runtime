from unittest.mock import MagicMock, patch

from inland_empire.memory import vector_store


def test_create_memory_store_always_uses_chroma(monkeypatch):
    # Local-first: the vector layer is always Chroma (Postgres was removed).
    chroma_cls = MagicMock()
    monkeypatch.setattr(vector_store, "ChromaMemoryStore", chroma_cls)

    store = vector_store.create_memory_store()

    assert store is chroma_cls.return_value


def test_user_thought_triggers_collection_uses_configured_embedding_function():
    """Regression: the activation index must be created with the CONFIGURED
    embedding function. Without it Chroma falls back to its default 384-dim
    ONNX embedder while queries embed with the provider (e.g. 4096-dim),
    breaking every vector query with a dimension mismatch."""
    collections: dict[str, dict] = {}

    def fake_get_or_create(name, **kwargs):
        collections[name] = kwargs
        return MagicMock()

    client = MagicMock()
    client.get_or_create_collection.side_effect = fake_get_or_create

    with patch("chromadb.PersistentClient", return_value=client):
        vector_store.ChromaMemoryStore(persist_dir="/tmp/fake")

    assert collections["user_thought_triggers"].get("embedding_function") is not None
