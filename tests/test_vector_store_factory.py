from unittest.mock import MagicMock

from inland_empire.memory import vector_store


def test_create_memory_store_always_uses_chroma(monkeypatch):
    # Local-first: the vector layer is always Chroma (Postgres was removed).
    chroma_cls = MagicMock()
    monkeypatch.setattr(vector_store, "ChromaMemoryStore", chroma_cls)

    store = vector_store.create_memory_store()

    assert store is chroma_cls.return_value
