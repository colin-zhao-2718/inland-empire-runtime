from pathlib import Path

import chromadb

from inland_empire.logic.generate_thought_images import run_definition_driven_generation
from inland_empire.logic.thought_reference_seed import REFERENCE_COLLECTION_NAME
from inland_empire.persistence import runtime_store as database
from tests.path_helpers import build_content_test_paths


def _seed_game_definition(
    *,
    thought_definition_id: str,
    name: str,
    english_name: str,
    image_prompt: str,
    image_url: str | None = None,
) -> None:
    database.upsert_thought_definition(
        thought_definition_id=thought_definition_id,
        source_type="game_seeded",
        creator_user_id=None,
        name=name,
        english_name=english_name,
        problem=f"{name} 的问题",
        resolution=f"{name} 的结论",
        trigger_semantics=[name, "雨"],
        semantic_text_version="v_seed",
        image_prompt=image_prompt,
        image_url=image_url,
    )


def test_run_definition_driven_generation_uses_sqlite_definitions_not_legacy_triggers(
    tmp_path,
):
    paths = build_content_test_paths(tmp_path)
    db_path = paths.runtime_db
    chroma_path = paths.chroma_dir
    image_dir = paths.images_dir

    database.set_db_path(str(db_path))
    database.init_db()
    _seed_game_definition(
        thought_definition_id="thought_game_rain",
        name="雨中的怀疑",
        english_name="Rain Suspicion",
        image_prompt="a drenched street",
    )

    client = chromadb.PersistentClient(path=str(chroma_path))
    reference = client.get_or_create_collection(REFERENCE_COLLECTION_NAME)
    reference.add(
        ids=["thought_game_rain"],
        documents=["雨中的怀疑\n雨中的问题"],
        metadatas=[{"semantic_text_version": "v_seed"}],
    )
    legacy = client.get_or_create_collection("thought_triggers")
    legacy.add(
        ids=["legacy_wrong"],
        documents=["legacy wrong"],
        metadatas=[{"name": "错误的旧思维", "image_prompt": "wrong prompt"}],
    )

    summary = run_definition_driven_generation(
        db_path=db_path,
        chroma_path=chroma_path,
        image_dir=image_dir,
        dry_run=True,
    )

    assert summary["reads"] == {
        "definition_truth": "sqlite.thought_definitions",
        "runtime_truth": None,
        "reference_index": REFERENCE_COLLECTION_NAME,
        "legacy_runtime_source": None,
    }
    assert summary["task_count"] == 1
    assert summary["pending_generation"] == ["thought_game_rain"]
    assert summary["tasks"][0]["name"] == "雨中的怀疑"
    assert summary["tasks"][0]["prompt"] == "a drenched street"
    assert summary["tasks"][0]["reference_present"] is True
    assert summary["tasks"][0]["output_filename"] == "thought_rain_suspicion.png"


def test_run_definition_driven_generation_does_not_touch_user_runtime_state(
    tmp_path, monkeypatch
):
    paths = build_content_test_paths(tmp_path)
    db_path = paths.runtime_db
    chroma_path = paths.chroma_dir
    image_dir = paths.images_dir

    database.set_db_path(str(db_path))
    database.init_db()
    _seed_game_definition(
        thought_definition_id="thought_game_rain",
        name="雨中的怀疑",
        english_name="Rain Suspicion",
        image_prompt="a drenched street",
        image_url="/images/custom_rain.png",
    )
    user_id = database.create_user("image_user", "hash")
    database.upsert_thought_definition(
        thought_definition_id="tdf_user_runtime",
        source_type="user_generated",
        creator_user_id=user_id,
        name="只属于用户的思维",
        problem="用户的问题",
        resolution="用户的结论",
        trigger_semantics=["用户"],
        semantic_text_version="v_user",
        image_prompt="user prompt",
    )
    database.create_user_thought(
        user_id=user_id,
        thought_definition_id="tdf_user_runtime",
        state="internalized",
        progress=2,
    )

    client = chromadb.PersistentClient(path=str(chroma_path))
    client.get_or_create_collection(REFERENCE_COLLECTION_NAME)

    def _fake_generate(prompt: str, output_path: str) -> str:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"fake-image")
        return output_path

    monkeypatch.setattr(
        "inland_empire.logic.generate_thought_images.generate_thought_image",
        _fake_generate,
    )

    summary = run_definition_driven_generation(
        db_path=db_path,
        chroma_path=chroma_path,
        image_dir=image_dir,
        dry_run=False,
        sleep_seconds=0,
    )

    user_payloads = database.list_user_runtime_thought_payloads(user_id)
    assert len(user_payloads) == 1
    assert user_payloads[0]["thought_definition_id"] == "tdf_user_runtime"
    assert user_payloads[0]["source_type"] == "user_generated"

    assert summary["generated_count"] == 1
    assert summary["writes"] == {
        "image_files": True,
        "definition_truth": False,
        "runtime_truth": False,
    }
    assert (image_dir / "custom_rain.png").exists()


def test_run_definition_driven_generation_dry_run_is_safe_on_realistic_state(
    tmp_path, monkeypatch
):
    paths = build_content_test_paths(tmp_path)
    db_path = paths.runtime_db
    chroma_path = paths.chroma_dir
    image_dir = paths.images_dir

    database.set_db_path(str(db_path))
    database.init_db()
    _seed_game_definition(
        thought_definition_id="thought_game_rain",
        name="雨中的怀疑",
        english_name="Rain Suspicion",
        image_prompt="a drenched street",
    )

    def _should_not_generate(*_args, **_kwargs):
        raise AssertionError("dry-run should not call image generation")

    monkeypatch.setattr(
        "inland_empire.logic.generate_thought_images.generate_thought_image",
        _should_not_generate,
    )

    summary = run_definition_driven_generation(
        db_path=db_path,
        chroma_path=chroma_path,
        image_dir=image_dir,
        dry_run=True,
        limit=1,
    )

    assert summary["generated_count"] == 0
    assert summary["pending_generation"] == ["thought_game_rain"]
    assert summary["writes"] == {
        "image_files": False,
        "definition_truth": False,
        "runtime_truth": False,
    }
    assert list(image_dir.iterdir()) == []
