from pathlib import Path

import chromadb

from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.logic.reseed_thought_triggers import run_reseed
from inland_empire.logic.thought_reference_seed import REFERENCE_COLLECTION_NAME
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.readiness import check_runtime_readiness
from inland_empire.utils.thought_identity import (
    build_thought_semantic_text,
    stable_thought_id,
)
from scripts.bootstrap_data import init_empty_structures
from tests.path_helpers import build_content_test_paths, build_runtime_test_paths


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


def _write_seed_files(base_dir: Path) -> tuple[Path, Path, Path]:
    paths = build_content_test_paths(base_dir, ensure_chroma=True)
    source_json = paths.thoughts_enriched_json
    image_dir = paths.images_dir
    chroma_dir = paths.chroma_dir

    (image_dir / "thought_rain_suspicion.png").write_bytes(b"png")
    source_json.write_text(
        """
        [
          {
            "name": "雨中的怀疑",
            "english_name": "Rain Suspicion",
            "problem": "一到下雨你就怀疑自己。",
            "resolution": "把怀疑转成观察。",
            "trigger_semantics": ["雨", "怀疑", "自我观察"],
            "required_progress": 6,
            "image_prompt": "a drenched street"
          },
          {
            "name": "未寄出的信",
            "english_name": "Unsent Letter",
            "problem": "总有一些话卡在喉咙里。",
            "resolution": "把未寄出的部分写给自己。",
            "trigger_semantics": ["信", "迟疑", "未说出口"],
            "required_progress": 5,
            "image_prompt": "a sealed envelope"
          }
        ]
        """,
        encoding="utf-8",
    )
    return source_json, image_dir, chroma_dir


def test_run_reseed_populates_sqlite_and_reference_corpus(tmp_path):
    source_json, image_dir, chroma_dir = _write_seed_files(tmp_path)
    db_path = build_runtime_test_paths(tmp_path).runtime_db

    summary = run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=FakeEmbeddingFunction(),
        semantic_text_version="v_seed",
    )

    assert summary["sqlite_seeded"] == 2
    assert summary["reference_corpus"]["count"] == 2
    assert summary["reference_corpus"]["rebuilt"] is True

    thought_definition_id = stable_thought_id(
        name="雨中的怀疑",
        english_name="Rain Suspicion",
    )
    definition = database.get_thought_definition(thought_definition_id)
    assert definition is not None
    assert definition["source_type"] == "game_seeded"
    assert definition["creator_user_id"] is None
    assert definition["semantic_text_version"] == "v_seed"
    assert definition["image_url"] == "/images/thought_rain_suspicion.png"

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(
        REFERENCE_COLLECTION_NAME,
        embedding_function=FakeEmbeddingFunction(),
    )
    expected_fingerprint = embedding_fingerprint()
    assert collection.metadata["embedding_fingerprint_json"]
    snapshot = collection.get(include=["documents", "metadatas"])
    assert set(snapshot["ids"]) == {
        stable_thought_id(name="雨中的怀疑", english_name="Rain Suspicion"),
        stable_thought_id(name="未寄出的信", english_name="Unsent Letter"),
    }

    rain_index = snapshot["ids"].index(thought_definition_id)
    assert snapshot["documents"][rain_index] == build_thought_semantic_text(
        "雨中的怀疑",
        "一到下雨你就怀疑自己。",
        ["雨", "怀疑", "自我观察"],
    )
    assert snapshot["metadatas"][rain_index] == {
        "thought_definition_id": thought_definition_id,
        "source_type": "game_seeded",
        "semantic_text_version": "v_seed",
        "name": "雨中的怀疑",
        "english_name": "Rain Suspicion",
    }
    assert database.get_runtime_metadata_json("embedding_fingerprint") == (
        expected_fingerprint
    )


def test_runtime_readiness_detects_embedding_fingerprint_mismatch(tmp_path):
    source_json, image_dir, chroma_dir = _write_seed_files(tmp_path)
    db_path = build_runtime_test_paths(
        tmp_path,
        db_name="inland_empire.db",
    ).runtime_db

    run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=FakeEmbeddingFunction(),
        semantic_text_version="v_seed",
    )
    database.set_runtime_metadata_json(
        "embedding_fingerprint",
        {
            "provider": "old-provider",
            "model": "old-model",
            "embeddings_url": "https://old.example.test/embeddings",
        },
    )

    report = check_runtime_readiness(
        data_dir=tmp_path,
        chroma_path=chroma_dir,
    )

    assert report["status"] == "needs_bootstrap"
    assert any(
        issue["code"] == "embedding_fingerprint_mismatch"
        for issue in report["issues"]
    )


def test_runtime_readiness_tolerates_malformed_runtime_metadata_json(tmp_path):
    source_json, image_dir, chroma_dir = _write_seed_files(tmp_path)
    db_path = build_runtime_test_paths(
        tmp_path,
        db_name="inland_empire.db",
    ).runtime_db

    run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=FakeEmbeddingFunction(),
        semantic_text_version="v_seed",
    )

    database.set_runtime_metadata("embedding_fingerprint", "{not-json")

    report = check_runtime_readiness(
        data_dir=tmp_path,
        chroma_path=chroma_dir,
    )

    assert report["status"] == "needs_bootstrap"
    assert any(
        issue["code"] == "missing_embedding_fingerprint"
        for issue in report["issues"]
    )


def test_runtime_readiness_uses_requested_data_dir_for_sqlite_checks(tmp_path):
    default_root = tmp_path / "default_runtime"
    requested_root = tmp_path / "requested_runtime"
    default_root.mkdir(parents=True, exist_ok=True)
    requested_root.mkdir(parents=True, exist_ok=True)

    default_db = build_runtime_test_paths(
        default_root,
        db_name="inland_empire.db",
    ).runtime_db
    requested_paths = build_runtime_test_paths(requested_root)
    requested_db = build_runtime_test_paths(
        requested_root,
        db_name="inland_empire.db",
    ).runtime_db
    requested_chroma = requested_paths.chroma_dir

    database.set_db_path(str(default_db))
    database.init_db()

    source_json, image_dir, _ = _write_seed_files(requested_root)
    run_reseed(
        source_json=source_json,
        chroma_path=requested_chroma,
        image_dir=image_dir,
        db_path=requested_db,
        embedding_function=FakeEmbeddingFunction(),
        semantic_text_version="v_seed",
    )

    report = check_runtime_readiness(
        data_dir=requested_root,
        chroma_path=requested_chroma,
    )

    assert report["status"] == "warning"
    assert report["sqlite"]["game_seeded_thought_definitions"] == 2
    assert not any(
        issue["code"] == "missing_game_thoughts" for issue in report["issues"]
    )


def test_run_reseed_skips_or_rebuilds_based_on_semantic_text_version(tmp_path):
    source_json, image_dir, chroma_dir = _write_seed_files(tmp_path)
    db_path = build_runtime_test_paths(tmp_path).runtime_db
    embed_fn = FakeEmbeddingFunction()

    first = run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=embed_fn,
        semantic_text_version="v1",
    )
    second = run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=embed_fn,
        semantic_text_version="v1",
    )
    third = run_reseed(
        source_json=source_json,
        chroma_path=chroma_dir,
        image_dir=image_dir,
        db_path=db_path,
        embedding_function=embed_fn,
        semantic_text_version="v2",
    )

    assert first["reference_corpus"]["rebuilt"] is True
    assert second["reference_corpus"] == {
        "collection": REFERENCE_COLLECTION_NAME,
        "rebuilt": False,
        "reason": "up_to_date",
        "count": 2,
    }
    assert third["reference_corpus"]["rebuilt"] is True
    assert third["reference_corpus"]["reason"] == "semantic_text_version_mismatch"


def test_init_empty_structures_creates_new_runtime_collections(tmp_path, monkeypatch):
    data_dir = build_runtime_test_paths(tmp_path / "data").base_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = build_runtime_test_paths(tmp_path / "data").runtime_db

    monkeypatch.setattr(
        "scripts.bootstrap_data.get_local_embedding_function",
        lambda: FakeEmbeddingFunction(),
    )
    database.set_db_path(str(db_path))
    init_empty_structures(data_dir)

    client = chromadb.PersistentClient(path=str(build_runtime_test_paths(tmp_path / "data").chroma_dir))
    assert client.get_collection("skill_dialogues").count() == 0
    assert client.get_collection(REFERENCE_COLLECTION_NAME).count() == 0
    assert client.get_collection("user_thought_triggers").count() == 0
    assert client.get_collection("inland_empire_memories").count() == 0


def test_init_empty_structures_preserves_legacy_thought_triggers_when_present(
    tmp_path, monkeypatch
):
    data_dir = build_runtime_test_paths(tmp_path / "data").base_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = build_runtime_test_paths(tmp_path / "data").runtime_db
    embed_fn = FakeEmbeddingFunction()

    client = chromadb.PersistentClient(path=str(build_runtime_test_paths(tmp_path / "data").chroma_dir))
    legacy = client.get_or_create_collection(
        "thought_triggers",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    legacy.add(
        ids=["legacy_1"],
        documents=["legacy thought trigger"],
        metadatas=[{"source_type": "game_seeded"}],
    )

    monkeypatch.setattr(
        "scripts.bootstrap_data.get_local_embedding_function",
        lambda: embed_fn,
    )
    database.set_db_path(str(db_path))
    init_empty_structures(data_dir)

    preserved = client.get_collection("thought_triggers", embedding_function=embed_fn)
    assert preserved.count() == 1
    assert preserved.get()["ids"] == ["legacy_1"]
