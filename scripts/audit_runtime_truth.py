import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC_DIR = SCRIPT_PROJECT_ROOT / "src"
if str(SCRIPT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_SRC_DIR))

import chromadb

from inland_empire.settings import (
    CHROMA_PATH,
    DB_PATH,
    PROJECT_ROOT,
    ensure_backend_on_path,
)

ensure_backend_on_path()
DEFAULT_DB_PATH = DB_PATH
DEFAULT_CHROMA_PATH = CHROMA_PATH
DEFAULT_PROJECT_ROOT = PROJECT_ROOT
REFERENCE_COLLECTION_NAME = "thought_reference_corpus"
USER_TRIGGER_COLLECTION_NAME = "user_thought_triggers"
LEGACY_TRIGGER_COLLECTION_NAME = "thought_triggers"


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        LIMIT 1
        """,
        (table_name,),
    )
    return cursor.fetchone() is not None


def _fetch_scalar(
    conn: sqlite3.Connection, query: str, params: tuple[Any, ...] = ()
) -> int:
    cursor = conn.cursor()
    cursor.execute(query, params)
    row = cursor.fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _load_definition_rows(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    if not _table_exists(conn, "thought_definitions"):
        return {}
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM thought_definitions")
    rows = cursor.fetchall()
    return {str(row["thought_definition_id"]): dict(row) for row in rows}


def _build_game_definition_indexes(
    definitions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_id: dict[str, str] = {}
    by_name: defaultdict[str, set[str]] = defaultdict(set)
    by_english_name: defaultdict[str, set[str]] = defaultdict(set)

    for definition_id, definition in definitions.items():
        if definition.get("source_type") != "game_seeded":
            continue
        by_id[definition_id] = definition_id
        name = str(definition.get("name") or "").strip().lower()
        english_name = str(definition.get("english_name") or "").strip().lower()
        if name:
            by_name[name].add(definition_id)
        if english_name:
            by_english_name[english_name].add(definition_id)

    return {
        "by_id": by_id,
        "by_name": by_name,
        "by_english_name": by_english_name,
    }


def _build_sqlite_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    if not _table_exists(conn, "thought_definitions"):
        return {}

    thought_definitions_total = _fetch_scalar(
        conn,
        "SELECT COUNT(*) FROM thought_definitions",
    )
    game_seeded_total = _fetch_scalar(
        conn,
        "SELECT COUNT(*) FROM thought_definitions WHERE source_type = 'game_seeded'",
    )
    user_generated_total = _fetch_scalar(
        conn,
        "SELECT COUNT(*) FROM thought_definitions WHERE source_type = 'user_generated'",
    )
    user_thoughts_total = _fetch_scalar(conn, "SELECT COUNT(*) FROM user_thoughts")
    user_skills_total = _fetch_scalar(conn, "SELECT COUNT(*) FROM user_skills")

    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT state, COUNT(*) AS count
        FROM user_thoughts
        GROUP BY state
        ORDER BY state ASC
        """
    )
    state_distribution = {
        str(row["state"]): int(row["count"]) for row in cursor.fetchall()
    }

    return {
        "thought_definitions_total": thought_definitions_total,
        "game_seeded_total": game_seeded_total,
        "user_generated_total": user_generated_total,
        "user_thoughts_total": user_thoughts_total,
        "user_thoughts_by_state": state_distribution,
        "user_skills_total": user_skills_total,
    }


def _collection_count(
    client: chromadb.PersistentClient,
    name: str,
) -> int | None:
    try:
        return client.get_collection(name).count()
    except Exception:
        return None


def _collection_snapshot(
    client: chromadb.PersistentClient,
    name: str,
    *,
    include: list[str] | None = None,
) -> dict[str, Any]:
    try:
        collection = client.get_collection(name)
    except Exception:
        return {"ids": [], "metadatas": [], "documents": []}

    count = collection.count()
    if count == 0:
        return {"ids": [], "metadatas": [], "documents": []}
    return collection.get(include=include or ["metadatas"], limit=count)


def _build_chroma_summary(chroma_path: Path) -> dict[str, Any]:
    client = chromadb.PersistentClient(path=str(chroma_path))
    collections = sorted(collection.name for collection in client.list_collections())
    return {
        "collections": collections,
        "thought_reference_corpus_count": _collection_count(
            client, REFERENCE_COLLECTION_NAME
        ),
        "thought_triggers_count": _collection_count(
            client, LEGACY_TRIGGER_COLLECTION_NAME
        ),
        "user_thought_triggers_count": _collection_count(
            client, USER_TRIGGER_COLLECTION_NAME
        ),
    }


def _build_anomaly_summary(
    conn: sqlite3.Connection,
    *,
    chroma_path: Path,
) -> dict[str, Any]:
    anomalies = {
        "orphaned_user_thoughts": 0,
        "state_is_activatable_mismatches": 0,
        "non_activatable_user_thought_triggers": 0,
        "orphaned_user_thought_trigger_entries": 0,
        "user_thought_trigger_user_mismatches": 0,
        "blank_definition_semantic_text_versions": 0,
        "blank_reference_corpus_semantic_text_versions": 0,
        "blank_user_trigger_semantic_text_versions": 0,
        "definition_semantic_text_versions": [],
    }

    if _table_exists(conn, "user_thoughts") and _table_exists(
        conn, "thought_definitions"
    ):
        anomalies["orphaned_user_thoughts"] = _fetch_scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM user_thoughts ut
            LEFT JOIN thought_definitions td
                ON td.thought_definition_id = ut.thought_definition_id
            WHERE td.thought_definition_id IS NULL
            """,
        )
        anomalies["state_is_activatable_mismatches"] = _fetch_scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM user_thoughts
            WHERE
                (state = 'internalized' AND is_activatable != 1)
                OR
                (state IN ('forgotten', 'researching', 'discovered') AND is_activatable != 0)
            """,
        )
        anomalies["blank_definition_semantic_text_versions"] = _fetch_scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM thought_definitions
            WHERE semantic_text_version IS NULL OR TRIM(semantic_text_version) = ''
            """,
        )
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT DISTINCT semantic_text_version
            FROM thought_definitions
            WHERE semantic_text_version IS NOT NULL AND TRIM(semantic_text_version) != ''
            ORDER BY semantic_text_version ASC
            """
        )
        anomalies["definition_semantic_text_versions"] = [
            str(row["semantic_text_version"]) for row in cursor.fetchall()
        ]

    client = chromadb.PersistentClient(path=str(chroma_path))

    reference_snapshot = _collection_snapshot(
        client,
        REFERENCE_COLLECTION_NAME,
        include=["metadatas"],
    )
    anomalies["blank_reference_corpus_semantic_text_versions"] = sum(
        1
        for metadata in reference_snapshot.get("metadatas", [])
        if not str((metadata or {}).get("semantic_text_version") or "").strip()
    )

    trigger_snapshot = _collection_snapshot(
        client,
        USER_TRIGGER_COLLECTION_NAME,
        include=["metadatas"],
    )
    anomalies["blank_user_trigger_semantic_text_versions"] = sum(
        1
        for metadata in trigger_snapshot.get("metadatas", [])
        if not str((metadata or {}).get("semantic_text_version") or "").strip()
    )

    if trigger_snapshot.get("ids"):
        cursor = conn.cursor()
        for index, user_thought_id in enumerate(trigger_snapshot["ids"]):
            metadata = (
                trigger_snapshot.get("metadatas", [])[index]
                if index < len(trigger_snapshot.get("metadatas", []))
                else {}
            ) or {}
            cursor.execute(
                """
                SELECT user_id, state, is_activatable
                FROM user_thoughts
                WHERE user_thought_id = ?
                """,
                (user_thought_id,),
            )
            row = cursor.fetchone()
            if not row:
                anomalies["orphaned_user_thought_trigger_entries"] += 1
                continue
            if str(row["state"]) != "internalized" or int(row["is_activatable"]) != 1:
                anomalies["non_activatable_user_thought_triggers"] += 1
            if str(metadata.get("user_id") or "") != str(row["user_id"]):
                anomalies["user_thought_trigger_user_mismatches"] += 1

    return anomalies


def _categorize_legacy_dependency(path: Path, function_name: str, snippet: str) -> str:
    lower_snippet = snippet.lower()
    lower_function = function_name.lower()
    if path.name == "session_manager.py":
        return "session_consistency"
    if lower_snippet.startswith("def "):
        return "other"
    if "query_thought_triggers(" in lower_snippet and "debug" not in lower_function:
        return "dual_read"
    return "other"


def _scan_legacy_thought_trigger_dependencies(
    project_root: Path,
) -> list[dict[str, Any]]:
    package_root = project_root / "src" / "inland_empire"
    target_files: list[Path] = []
    for relative_dir in ["core", "memory", "managers", "logic"]:
        directory = package_root / relative_dir
        if directory.exists():
            target_files.extend(directory.rglob("*.py"))

    legacy_trigger_pattern = re.compile(r"(?<!user_)thought_triggers\b")
    legacy_query_pattern = re.compile(r"\bquery_thought_triggers\(")

    dependencies: list[dict[str, Any]] = []
    for path in sorted(target_files):
        rel_path = path.relative_to(project_root)
        current_function = "<module>"
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            function_match = re.match(r"def\s+([a-zA-Z0-9_]+)\(", stripped)
            if function_match:
                current_function = function_match.group(1)

            if not (
                legacy_trigger_pattern.search(stripped)
                or legacy_query_pattern.search(stripped)
            ):
                continue

            dependencies.append(
                {
                    "path": str(rel_path),
                    "line": line_number,
                    "function": current_function,
                    "category": _categorize_legacy_dependency(
                        path,
                        current_function,
                        stripped,
                    ),
                    "snippet": stripped,
                }
            )
    return dependencies


def _group_legacy_dependencies(
    dependencies: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped = {
        "dual_read": [],
        "session_consistency": [],
        "other": [],
    }
    for dependency in dependencies:
        category = str(dependency.get("category") or "other")
        if category not in grouped:
            grouped["other"].append(dependency)
            continue
        grouped[category].append(dependency)
    return grouped


def _build_audit_summary(
    *,
    sqlite_summary: dict[str, Any],
    chroma_summary: dict[str, Any],
    anomalies: dict[str, Any],
    grouped_dependencies: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    runtime_critical = [
        {
            "category": "dual_read",
            "paths": sorted(
                {
                    dependency["path"]
                    for dependency in grouped_dependencies.get("dual_read", [])
                }
            ),
        },
        {
            "category": "session_consistency",
            "paths": sorted(
                {
                    dependency["path"]
                    for dependency in grouped_dependencies.get(
                        "session_consistency", []
                    )
                }
            ),
        },
    ]
    cleanup_candidates = sorted(
        {dependency["path"] for dependency in grouped_dependencies.get("other", [])}
    )

    return {
        "runtime_truth_status": {
            "thought_definitions_total": sqlite_summary.get(
                "thought_definitions_total", 0
            ),
            "user_thoughts_total": sqlite_summary.get("user_thoughts_total", 0),
            "user_skills_total": sqlite_summary.get("user_skills_total", 0),
            "thought_reference_corpus_count": chroma_summary.get(
                "thought_reference_corpus_count"
            ),
            "user_thought_triggers_count": chroma_summary.get(
                "user_thought_triggers_count"
            ),
        },
        "critical_compatibility_dependencies": [
            item for item in runtime_critical if item["paths"]
        ],
        "cleanup_candidates": cleanup_candidates,
        "anomaly_totals": {
            key: value
            for key, value in anomalies.items()
            if key != "definition_semantic_text_versions"
        },
    }


def audit_runtime_truth(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    chroma_path: Path = DEFAULT_CHROMA_PATH,
    project_root: Path = DEFAULT_PROJECT_ROOT,
) -> dict[str, Any]:
    conn = _open_readonly_db(db_path)
    try:
        sqlite_summary = _build_sqlite_summary(conn)
        chroma_summary = _build_chroma_summary(chroma_path)
        anomalies = _build_anomaly_summary(conn, chroma_path=chroma_path)
        flat_dependencies = _scan_legacy_thought_trigger_dependencies(project_root)
        grouped_dependencies = _group_legacy_dependencies(flat_dependencies)
        return {
            "db_path": str(db_path),
            "chroma_path": str(chroma_path),
            "sqlite": sqlite_summary,
            "chroma": chroma_summary,
            "anomalies": anomalies,
            "legacy_thought_triggers_dependencies": grouped_dependencies,
            "summary": _build_audit_summary(
                sqlite_summary=sqlite_summary,
                chroma_summary=chroma_summary,
                anomalies=anomalies,
                grouped_dependencies=grouped_dependencies,
            ),
        }
    finally:
        conn.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only audit of runtime truth status, Chroma collections, "
            "and remaining thought_triggers compatibility dependencies."
        )
    )
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="Path to the SQLite runtime database.",
    )
    parser.add_argument(
        "--chroma-path",
        default=str(DEFAULT_CHROMA_PATH),
        help="Path to the Chroma persistence directory.",
    )
    parser.add_argument(
        "--project-root",
        default=str(DEFAULT_PROJECT_ROOT),
        help="Project root used to scan runtime files for legacy thought_triggers dependencies.",
    )
    return parser.parse_args()


def main() -> dict[str, Any]:
    args = parse_args()
    summary = audit_runtime_truth(
        db_path=Path(args.db_path),
        chroma_path=Path(args.chroma_path),
        project_root=Path(args.project_root),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
