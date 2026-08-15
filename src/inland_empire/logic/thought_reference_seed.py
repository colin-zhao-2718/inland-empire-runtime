import json
import logging
from pathlib import Path
from typing import Any

import chromadb

from inland_empire.errors import (
    REFERENCE_CORPUS_DELETE_FAILED,
    VECTOR_OPERATION_FAILED,
)
from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.persistence import runtime_store as database
from inland_empire.utils.thought_identity import (
    SEMANTIC_TEXT_VERSION,
    build_thought_semantic_text,
    normalize_trigger_semantics,
    stable_thought_id,
    thought_image_filename,
)

logger = logging.getLogger(__name__)

REFERENCE_COLLECTION_NAME = "thought_reference_corpus"
EMBEDDING_FINGERPRINT_METADATA_KEY = "embedding_fingerprint_json"
RUNTIME_EMBEDDING_FINGERPRINT_KEY = "embedding_fingerprint"


def collection_embedding_metadata() -> dict[str, str]:
    fingerprint = embedding_fingerprint()
    return {
        "hnsw:space": "cosine",
        EMBEDDING_FINGERPRINT_METADATA_KEY: json.dumps(
            fingerprint, ensure_ascii=False, sort_keys=True
        ),
    }


def load_seed_thoughts(source_json: Path) -> list[dict[str, Any]]:
    if not source_json.exists():
        raise FileNotFoundError(f"Missing source: {source_json}")
    return json.loads(source_json.read_text(encoding="utf-8"))


def build_game_seed_records(
    thoughts: list[dict[str, Any]],
    *,
    image_dir: Path,
    semantic_text_version: str = SEMANTIC_TEXT_VERSION,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for thought in thoughts:
        name = str(thought.get("name", "")).strip()
        english_name = str(thought.get("english_name", "")).strip()
        if not name:
            continue

        thought_definition_id = stable_thought_id(
            name=name,
            english_name=english_name,
        )
        trigger_terms = normalize_trigger_semantics(
            thought.get("trigger_semantics", [])
        )
        image_filename = thought_image_filename(english_name)
        image_url = (
            f"/images/{image_filename}"
            if image_filename and (image_dir / image_filename).exists()
            else ""
        )
        records.append(
            {
                "thought_definition_id": thought_definition_id,
                "source_type": "game_seeded",
                "creator_user_id": None,
                "name": name,
                "english_name": english_name,
                "problem": thought.get("problem", ""),
                "resolution": thought.get("resolution", ""),
                "research_modifiers": thought.get("research_modifiers", {}) or {},
                "resolution_modifiers": thought.get("resolution_modifiers", {}) or {},
                "event_buffs": thought.get("event_buffs", {}) or {},
                "narrative_override": thought.get("narrative_override"),
                "required_progress": int(thought.get("required_progress", 10) or 10),
                "trigger_semantics": trigger_terms,
                "semantic_text_version": semantic_text_version,
                "image_prompt": thought.get("image_prompt", ""),
                "image_url": image_url,
                "semantic_text": build_thought_semantic_text(
                    name,
                    thought.get("problem", ""),
                    trigger_terms,
                ),
                "reference_metadata": {
                    "thought_definition_id": thought_definition_id,
                    "source_type": "game_seeded",
                    "semantic_text_version": semantic_text_version,
                    "name": name,
                    "english_name": english_name,
                },
            }
        )
    return records


def sync_game_seed_definitions(records: list[dict[str, Any]]) -> int:
    for record in records:
        database.upsert_thought_definition(
            thought_definition_id=record["thought_definition_id"],
            source_type=record["source_type"],
            creator_user_id=record["creator_user_id"],
            name=record["name"],
            english_name=record["english_name"],
            problem=record["problem"],
            resolution=record["resolution"],
            research_modifiers=record["research_modifiers"],
            resolution_modifiers=record["resolution_modifiers"],
            event_buffs=record["event_buffs"],
            narrative_override=record["narrative_override"],
            required_progress=record["required_progress"],
            trigger_semantics=record["trigger_semantics"],
            semantic_text_version=record["semantic_text_version"],
            image_prompt=record["image_prompt"],
            image_url=record["image_url"],
        )
    return len(records)


def reference_corpus_needs_rebuild(
    collection: Any,
    records: list[dict[str, Any]],
) -> tuple[bool, str]:
    expected_ids = {record["thought_definition_id"] for record in records}
    expected_version = {record["semantic_text_version"] for record in records} or {
        SEMANTIC_TEXT_VERSION
    }

    if collection.count() != len(records):
        return True, "count_mismatch"

    metadata = getattr(collection, "metadata", None) or {}
    stored_fingerprint = metadata.get(EMBEDDING_FINGERPRINT_METADATA_KEY)
    expected_fingerprint = collection_embedding_metadata()[
        EMBEDDING_FINGERPRINT_METADATA_KEY
    ]
    if stored_fingerprint != expected_fingerprint:
        return True, "embedding_fingerprint_mismatch"

    snapshot = collection.get(limit=max(collection.count(), 1), include=["metadatas"])
    existing_ids = set(snapshot.get("ids", []) or [])
    if existing_ids != expected_ids:
        return True, "id_mismatch"

    existing_versions = {
        str(meta.get("semantic_text_version", ""))
        for meta in snapshot.get("metadatas", []) or []
    }
    if existing_versions != expected_version:
        return True, "semantic_text_version_mismatch"

    return False, "up_to_date"


def rebuild_reference_corpus(
    client: chromadb.PersistentClient,
    records: list[dict[str, Any]],
    *,
    embedding_function: Any,
    force: bool = False,
) -> dict[str, Any]:
    existing_collection = None
    try:
        existing_collection = client.get_collection(
            REFERENCE_COLLECTION_NAME,
            embedding_function=embedding_function,
        )
    except ValueError:
        # Chroma raises ValueError for a missing collection — a normal
        # pre-bootstrap state.
        existing_collection = None
    except Exception as exc:
        logger.warning(
            "reference corpus probe degraded code=%s error=%s",
            VECTOR_OPERATION_FAILED,
            exc,
        )
        existing_collection = None

    if existing_collection and not force:
        needs_rebuild, reason = reference_corpus_needs_rebuild(
            existing_collection, records
        )
        if not needs_rebuild:
            return {
                "collection": REFERENCE_COLLECTION_NAME,
                "rebuilt": False,
                "reason": reason,
                "count": existing_collection.count(),
            }
    else:
        reason = "forced_rebuild" if force else "missing_collection"

    try:
        client.delete_collection(REFERENCE_COLLECTION_NAME)
    except ValueError:
        # deleting an already-missing collection is a no-op outcome
        pass
    except Exception as exc:
        logger.warning(
            "reference corpus delete degraded code=%s error=%s",
            REFERENCE_CORPUS_DELETE_FAILED,
            exc,
        )

    collection = client.create_collection(
        name=REFERENCE_COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata=collection_embedding_metadata(),
    )
    if records:
        collection.add(
            ids=[record["thought_definition_id"] for record in records],
            documents=[record["semantic_text"] for record in records],
            metadatas=[record["reference_metadata"] for record in records],
        )

    return {
        "collection": REFERENCE_COLLECTION_NAME,
        "rebuilt": True,
        "reason": reason,
        "count": collection.count(),
    }


def reseed_game_seeded_thoughts(
    *,
    source_json: Path,
    chroma_path: Path,
    image_dir: Path,
    embedding_function: Any,
    force_rebuild: bool = False,
    semantic_text_version: str = SEMANTIC_TEXT_VERSION,
) -> dict[str, Any]:
    thoughts = load_seed_thoughts(source_json)
    records = build_game_seed_records(
        thoughts,
        image_dir=image_dir,
        semantic_text_version=semantic_text_version,
    )
    database.init_db()
    sqlite_count = sync_game_seed_definitions(records)
    client = chromadb.PersistentClient(path=str(chroma_path))
    chroma_summary = rebuild_reference_corpus(
        client,
        records,
        embedding_function=embedding_function,
        force=force_rebuild,
    )
    database.set_runtime_metadata_json(
        RUNTIME_EMBEDDING_FINGERPRINT_KEY,
        embedding_fingerprint(),
    )
    return {
        "source_count": len(thoughts),
        "sqlite_seeded": sqlite_count,
        "semantic_text_version": semantic_text_version,
        "reference_corpus": chroma_summary,
    }
