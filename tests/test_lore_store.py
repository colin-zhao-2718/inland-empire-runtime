import json
from unittest.mock import MagicMock, patch

from inland_empire.lore.lore_store import LoreStore


class FakeEmbeddingFunction:
    @staticmethod
    def name() -> str:
        return "fake_embedding"

    @staticmethod
    def build_from_config(config: dict):
        return FakeEmbeddingFunction()

    def get_config(self) -> dict:
        return {"name": self.name()}

    def is_legacy(self) -> bool:
        return False

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def __call__(self, input):
        texts = [input] if isinstance(input, str) else [str(item) for item in input]
        return [self._embed(text) for text in texts]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self(texts)

    def embed_query(self, input: str = None, text: str = None) -> list[float]:
        value = input if input is not None else text
        return self._embed(str(value or ""))

    @staticmethod
    def _embed(text: str) -> list[float]:
        buckets = [0.0, 0.0, 0.0]
        for index, char in enumerate(text):
            buckets[index % 3] += (ord(char) % 31) / 31.0
        return buckets


def test_build_from_json_prints_batch_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "inland_empire.lore.lore_store.get_local_embedding_function",
        lambda: FakeEmbeddingFunction(),
    )
    monkeypatch.setattr("inland_empire.lore.lore_store.time.sleep", lambda _: None)

    payload = [
        {
            "skill_cn": "共情",
            "skill_en": "Empathy",
            "check_result": "成功",
            "dialogue": "你感觉到他很难过。",
            "context_before": ["他沉默了很久。"],
            "context_after": ["风从窗边吹进来。"],
        },
        {
            "skill_cn": "权威",
            "skill_en": "Authority",
            "check_result": "失败",
            "dialogue": "你没能压住场子。",
            "context_before": ["他们开始质疑你。"],
            "context_after": ["空气突然紧张起来。"],
        },
        {
            "skill_cn": "内陆帝国",
            "skill_en": "Inland Empire",
            "check_result": "被动",
            "dialogue": "这地方在低声说话。",
            "context_before": [],
            "context_after": [],
        },
    ]
    json_path = tmp_path / "skill_dialogues.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    store = LoreStore(persist_dir=str(tmp_path / "chroma"))
    count = store.build_from_json(str(json_path), batch_size=2)

    captured = capsys.readouterr()
    assert count == 3
    assert (
        "[lore] building skill_dialogues from 3 records in 2 batches (batch_size=2)"
        in captured.out
    )
    assert "[lore] batch 1/2 complete (2/3)" in captured.out
    assert "[lore] batch 2/2 complete (3/3)" in captured.out


def test_lore_store_does_not_delete_collection_on_embedding_conflict(tmp_path):
    """Embedding-function conflict must not delete the existing collection."""
    client = MagicMock()
    client.get_or_create_collection.side_effect = ValueError(
        "Collection already exists with embedding function other"
    )
    with patch(
        "inland_empire.lore.lore_store.chromadb.PersistentClient",
        return_value=client,
    ):
        store = LoreStore(persist_dir=str(tmp_path / "chroma"))

    assert store.collection is None
    assert store.count() == 0
    client.delete_collection.assert_not_called()
    client.create_collection.assert_not_called()


def test_query_returns_empty_when_collection_unavailable(tmp_path):
    client = MagicMock()
    client.get_or_create_collection.side_effect = ValueError("conflict")
    with patch(
        "inland_empire.lore.lore_store.chromadb.PersistentClient",
        return_value=client,
    ):
        store = LoreStore(persist_dir=str(tmp_path / "chroma"))

    assert store.query(skill_en="Logic", user_message="你好") == []


def test_query_caches_embedding_per_user_message(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "inland_empire.lore.lore_store.get_local_embedding_function",
        lambda: FakeEmbeddingFunction(),
    )
    monkeypatch.setattr("inland_empire.lore.lore_store.time.sleep", lambda _: None)
    payload = [
        {
            "skill_cn": "共情",
            "skill_en": "Empathy",
            "check_result": "成功",
            "dialogue": "你感觉到他很难过。",
            "context_before": ["他沉默了很久。"],
            "context_after": ["风从窗边吹进来。"],
        }
    ]
    json_path = tmp_path / "skill_dialogues.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    store = LoreStore(persist_dir=str(tmp_path / "chroma"))
    store.build_from_json(str(json_path), batch_size=2)

    calls: list[str] = []

    def counting_embed(input=None, text=None):
        value = input if input is not None else text
        calls.append(str(value or ""))
        return FakeEmbeddingFunction._embed(str(value or ""))

    store.embedding_function = type(
        "CountingEmbedding",
        (),
        {"embed_query": counting_embed},
    )()

    store.query("Empathy", "同样的提问", check_result="成功")
    store.query("Empathy", "同样的提问", check_result="成功")
    assert len(calls) == 1
