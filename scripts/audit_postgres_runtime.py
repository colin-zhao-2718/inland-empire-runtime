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

from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.persistence.postgres.connection import get_db

REQUIRED_TABLES = [
    "users",
    "user_profiles",
    "thought_definitions",
    "user_thoughts",
    "user_skills",
    "chat_messages",
    "user_memories",
    "user_memory_evidence",
    "user_memory_checkpoints",
    "runtime_metadata",
    "thought_reference_corpus",
    "user_thought_triggers",
    "skill_dialogues",
    "memory_vectors",
]


def build_report() -> dict[str, Any]:
    expected_fingerprint = embedding_fingerprint()
    with get_db() as conn:
        extension = conn.execute(
            "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        table_rows = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_name = ANY(%s)
            ORDER BY table_name
            """,
            (REQUIRED_TABLES,),
        ).fetchall()
        counts = {}
        for table in REQUIRED_TABLES:
            if table in {row["table_name"] for row in table_rows}:
                counts[table] = conn.execute(
                    f"SELECT COUNT(*)::int AS count FROM {table}"
                ).fetchone()["count"]
        metadata = conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = 'embedding_fingerprint'"
        ).fetchone()
    present = {row["table_name"] for row in table_rows}
    stored = metadata["value"] if metadata else None
    return {
        "status": (
            "ready"
            if extension and not (set(REQUIRED_TABLES) - present)
            else "schema_gap"
        ),
        "pgvector": "ready" if extension else "missing",
        "missing_tables": sorted(set(REQUIRED_TABLES) - present),
        "counts": counts,
        "embedding": {
            "expected": expected_fingerprint,
            "stored": stored,
            "matches": stored == expected_fingerprint,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Neon Postgres runtime data.")
    parser.parse_args()
    print(json.dumps(build_report(), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
