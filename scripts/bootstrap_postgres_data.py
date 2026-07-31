from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC_DIR = SCRIPT_PROJECT_ROOT / "src"
if str(SCRIPT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_SRC_DIR))

from inland_empire.llm.local_embedding import (
    embedding_fingerprint,
    get_local_embedding_function,
)
from inland_empire.logic.thought_reference_seed import (
    build_game_seed_records,
    load_seed_thoughts,
)
from inland_empire.persistence.postgres.connection import get_db
from inland_empire.persistence.postgres.runtime_store import (
    init_db,
    set_runtime_metadata_json,
)
from inland_empire.settings import SOURCE_DATA_DIR


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def seed_thoughts(*, source_json: Path, image_dir: Path, embed: bool) -> int:
    records = build_game_seed_records(
        load_seed_thoughts(source_json),
        image_dir=image_dir,
    )
    embed_fn = get_local_embedding_function() if embed else None
    fingerprint = embedding_fingerprint()
    with get_db() as conn:
        for record in records:
            conn.execute(
                """
                INSERT INTO thought_definitions (
                    thought_definition_id, source_type, creator_user_id, name,
                    english_name, problem, resolution, research_modifiers,
                    resolution_modifiers, event_buffs, narrative_override,
                    required_progress, trigger_semantics, semantic_text_version,
                    image_prompt, image_url, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                    %s, %s, %s::jsonb, %s, %s, %s, now()
                )
                ON CONFLICT(thought_definition_id) DO UPDATE SET
                    source_type = excluded.source_type,
                    creator_user_id = excluded.creator_user_id,
                    name = excluded.name,
                    english_name = excluded.english_name,
                    problem = excluded.problem,
                    resolution = excluded.resolution,
                    research_modifiers = excluded.research_modifiers,
                    resolution_modifiers = excluded.resolution_modifiers,
                    event_buffs = excluded.event_buffs,
                    narrative_override = excluded.narrative_override,
                    required_progress = excluded.required_progress,
                    trigger_semantics = excluded.trigger_semantics,
                    semantic_text_version = excluded.semantic_text_version,
                    image_prompt = excluded.image_prompt,
                    image_url = excluded.image_url,
                    updated_at = now()
                """,
                (
                    record["thought_definition_id"],
                    record["source_type"],
                    record["creator_user_id"],
                    record["name"],
                    record["english_name"],
                    record["problem"],
                    record["resolution"],
                    json.dumps(record["research_modifiers"], ensure_ascii=False),
                    json.dumps(record["resolution_modifiers"], ensure_ascii=False),
                    json.dumps(record["event_buffs"], ensure_ascii=False),
                    record["narrative_override"],
                    record["required_progress"],
                    json.dumps(record["trigger_semantics"], ensure_ascii=False),
                    record["semantic_text_version"],
                    record["image_prompt"],
                    record["image_url"],
                ),
            )
            vector = (
                _vector_literal(embed_fn.embed_query(record["semantic_text"]))
                if embed_fn
                else None
            )
            conn.execute(
                """
                INSERT INTO thought_reference_corpus (
                    thought_definition_id, document, embedding, source_type,
                    semantic_text_version, metadata, embedding_fingerprint, updated_at
                ) VALUES (%s, %s, %s::vector, %s, %s, %s::jsonb, %s::jsonb, now())
                ON CONFLICT(thought_definition_id) DO UPDATE SET
                    document = excluded.document,
                    embedding = excluded.embedding,
                    source_type = excluded.source_type,
                    semantic_text_version = excluded.semantic_text_version,
                    metadata = excluded.metadata,
                    embedding_fingerprint = excluded.embedding_fingerprint,
                    updated_at = now()
                """,
                (
                    record["thought_definition_id"],
                    record["semantic_text"],
                    vector,
                    record["source_type"],
                    record["semantic_text_version"],
                    json.dumps(record["reference_metadata"], ensure_ascii=False),
                    json.dumps(fingerprint, ensure_ascii=False, sort_keys=True),
                ),
            )
        conn.commit()
    set_runtime_metadata_json("embedding_fingerprint", fingerprint)
    return len(records)


def seed_skill_dialogues(*, source_json: Path, embed: bool, limit: int | None) -> int:
    dialogues: list[dict[str, Any]] = json.loads(source_json.read_text(encoding="utf-8"))
    if limit is not None:
        dialogues = dialogues[:limit]
    embed_fn = get_local_embedding_function() if embed else None
    fingerprint = embedding_fingerprint()
    with get_db() as conn:
        for idx, dialogue in enumerate(dialogues):
            ctx_before = dialogue.get("context_before", [])
            document = "\n".join(ctx_before[-3:]) if ctx_before else dialogue["dialogue"]
            vector = _vector_literal(embed_fn.embed_query(document)) if embed_fn else None
            conn.execute(
                """
                INSERT INTO skill_dialogues (
                    dialogue_id, document, embedding, skill_cn, skill_en,
                    check_result, dialogue, subtype, context_after,
                    metadata, embedding_fingerprint, updated_at
                ) VALUES (
                    %s, %s, %s::vector, %s, %s, %s, %s, %s,
                    %s::jsonb, %s::jsonb, %s::jsonb, now()
                )
                ON CONFLICT(dialogue_id) DO UPDATE SET
                    document = excluded.document,
                    embedding = excluded.embedding,
                    skill_cn = excluded.skill_cn,
                    skill_en = excluded.skill_en,
                    check_result = excluded.check_result,
                    dialogue = excluded.dialogue,
                    subtype = excluded.subtype,
                    context_after = excluded.context_after,
                    metadata = excluded.metadata,
                    embedding_fingerprint = excluded.embedding_fingerprint,
                    updated_at = now()
                """,
                (
                    f"dialogue_{idx}",
                    document,
                    vector,
                    dialogue["skill_cn"],
                    dialogue["skill_en"],
                    dialogue["check_result"],
                    dialogue["dialogue"],
                    dialogue.get("subtype") or "",
                    json.dumps(dialogue.get("context_after", []), ensure_ascii=False),
                    json.dumps({"source": "skill_dialogues.json"}, ensure_ascii=False),
                    json.dumps(fingerprint, ensure_ascii=False, sort_keys=True),
                ),
            )
        conn.commit()
    return len(dialogues)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicitly bootstrap Neon Postgres/pgvector runtime data."
    )
    parser.add_argument("--skip-schema", action="store_true")
    parser.add_argument("--skip-thoughts", action="store_true")
    parser.add_argument("--skip-lore", action="store_true")
    parser.add_argument("--embed", action="store_true", help="Store real embeddings.")
    parser.add_argument("--lore-limit", type=int)
    args = parser.parse_args()

    if not args.skip_schema:
        init_db()
    if not args.skip_thoughts:
        count = seed_thoughts(
            source_json=SOURCE_DATA_DIR / "game_thought_definitions.json",
            image_dir=SOURCE_DATA_DIR / "images",
            embed=args.embed,
        )
        print(f"postgres.thought_definitions={count}")
        print(f"postgres.thought_reference_corpus={count}")
    if not args.skip_lore:
        lore_source = SOURCE_DATA_DIR / "skill_dialogues.json"
        if not lore_source.exists():
            print(
                "[bootstrap] Skipping skill_dialogues: the source file contains "
                "third-party game dialogue and is not distributed with this repo.",
                file=sys.stderr,
            )
        else:
            count = seed_skill_dialogues(
                source_json=lore_source,
                embed=args.embed,
                limit=args.lore_limit,
            )
            print(f"postgres.skill_dialogues={count}")


if __name__ == "__main__":
    main()
