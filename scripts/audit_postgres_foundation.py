from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC_DIR = SCRIPT_PROJECT_ROOT / "src"
if str(SCRIPT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_SRC_DIR))

import chromadb

from inland_empire.persistence.postgres import SCHEMA_PATH
from inland_empire.settings import CHROMA_PATH, DATA_DIR, DB_PATH, POSTGRES_URL

SQLITE_RUNTIME_TABLES = {
    "users": {"id", "username", "password_hash", "display_name"},
    "user_profiles": {
        "user_id",
        "intellect",
        "psyche",
        "physique",
        "motorics",
        "has_onboarded",
    },
    "thought_definitions": {
        "thought_definition_id",
        "source_type",
        "creator_user_id",
        "name",
        "english_name",
        "problem",
        "resolution",
        "semantic_text_version",
        "image_prompt",
        "image_url",
    },
    "user_thoughts": {
        "user_thought_id",
        "user_id",
        "thought_definition_id",
        "state",
        "progress",
        "is_activatable",
        "activated_count",
    },
    "user_skills": {"user_id", "skill_name", "activated_count", "resonated_count"},
    "chat_messages": {"id", "user_id", "role", "content", "internal_monologues"},
    "user_memories": {
        "memory_id",
        "user_id",
        "memory_class",
        "slot_key",
        "topic",
        "value_text",
        "normalized_value",
        "status",
    },
    "user_memory_evidence": {"evidence_id", "memory_id", "message_id", "role"},
    "user_memory_checkpoints": {
        "user_id",
        "last_summarized_message_id",
        "pending_user_turns",
    },
    "runtime_metadata": {"key", "value", "updated_at"},
}

PGVECTOR_TABLES = {
    "thought_reference_corpus": {"thought_definition_id", "document", "embedding"},
    "user_thought_triggers": {"user_thought_id", "user_id", "document", "embedding"},
    "skill_dialogues": {"dialogue_id", "document", "embedding", "skill_en"},
    "memory_vectors": {"memory_vector_id", "user_id", "document", "embedding"},
}

CHROMA_COLLECTIONS = [
    "thought_reference_corpus",
    "user_thought_triggers",
    "skill_dialogues",
    "inland_empire_memories",
]


def load_postgres_schema(path: Path = SCHEMA_PATH) -> dict[str, set[str]]:
    sql = path.read_text(encoding="utf-8")
    tables: dict[str, set[str]] = {}
    pattern = re.compile(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-z_]+)\s*\((.*?)\);",
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(sql):
        table_name = match.group(1)
        body = match.group(2)
        columns: set[str] = set()
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("--"):
                continue
            if line.startswith(("'", ")")):
                continue
            first_token = line.split(maxsplit=1)[0].strip('" ,')
            if first_token.upper() in {
                "PRIMARY",
                "FOREIGN",
                "UNIQUE",
                "CHECK",
                "CONSTRAINT",
            }:
                continue
            columns.add(first_token)
        tables[table_name] = columns
    return tables


def audit_schema_coverage(schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    schema_tables = load_postgres_schema(schema_path)
    expected = SQLITE_RUNTIME_TABLES | PGVECTOR_TABLES
    missing_tables = sorted(set(expected) - set(schema_tables))
    missing_columns = {
        table: sorted(columns - schema_tables.get(table, set()))
        for table, columns in expected.items()
        if columns - schema_tables.get(table, set())
    }
    return {
        "schema_path": str(schema_path),
        "status": "ready" if not missing_tables and not missing_columns else "gap",
        "missing_tables": missing_tables,
        "missing_columns": missing_columns,
        "tables": {table: sorted(columns) for table, columns in schema_tables.items()},
    }


def audit_sqlite_runtime(db_path: Path = DB_PATH) -> dict[str, Any]:
    if not db_path.exists():
        return {"status": "missing", "path": str(db_path), "tables": {}}
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        table_names = sorted(str(row[0]) for row in rows)
        tables = {}
        for table_name in table_names:
            info_rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            tables[table_name] = [str(row[1]) for row in info_rows]
    finally:
        conn.close()
    return {"status": "present", "path": str(db_path), "tables": tables}


def audit_chroma_runtime(chroma_path: Path = CHROMA_PATH) -> dict[str, Any]:
    if not chroma_path.exists():
        return {"status": "missing", "path": str(chroma_path), "collections": {}}
    client = chromadb.PersistentClient(path=str(chroma_path))
    collections: dict[str, Any] = {}
    for name in CHROMA_COLLECTIONS:
        try:
            collection = client.get_collection(name)
        except Exception:
            collections[name] = {"status": "missing", "count": 0}
            continue
        collections[name] = {
            "status": "present",
            "count": collection.count(),
            "metadata": getattr(collection, "metadata", None) or {},
        }
    return {"status": "present", "path": str(chroma_path), "collections": collections}


def build_report(
    *,
    data_dir: Path = DATA_DIR,
    schema_path: Path = SCHEMA_PATH,
    db_path: Path | None = None,
    chroma_path: Path | None = None,
) -> dict[str, Any]:
    db_path = db_path or data_dir / "database" / "inland_empire.db"
    chroma_path = chroma_path or data_dir / "database" / "chroma"
    return {
        "postgres": {
            "configured": bool(POSTGRES_URL),
            "url_env": "set" if POSTGRES_URL else "unset",
            "schema": audit_schema_coverage(schema_path),
        },
        "sqlite": audit_sqlite_runtime(db_path),
        "chroma": audit_chroma_runtime(chroma_path),
        "notes": [
            "Dry-run only: does not connect to Neon or apply migrations.",
            "Current application runtime remains SQLite + Chroma.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit the planned Neon Postgres foundation without mutating data."
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--schema", default=str(SCHEMA_PATH))
    args = parser.parse_args()

    report = build_report(
        data_dir=Path(args.data_dir),
        schema_path=Path(args.schema),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
