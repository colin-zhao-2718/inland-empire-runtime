from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import chromadb

from inland_empire.errors import RUNTIME_DATA_UNREADABLE, VECTOR_OPERATION_FAILED
from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.logic.thought_reference_seed import (
    EMBEDDING_FINGERPRINT_METADATA_KEY,
    REFERENCE_COLLECTION_NAME,
    RUNTIME_EMBEDDING_FINGERPRINT_KEY,
)
from inland_empire.persistence import runtime_store
from inland_empire.settings import CHROMA_PATH, DATA_DIR

logger = logging.getLogger(__name__)

SKILL_DIALOGUES_COLLECTION = "skill_dialogues"
BOOTSTRAP_COMMAND = ".venv/bin/python scripts/bootstrap_data.py"


def check_runtime_readiness(
    *,
    data_dir: Path = DATA_DIR,
    chroma_path: Path = CHROMA_PATH,
) -> dict[str, Any]:
    db_path = Path(data_dir) / "database" / "inland_empire.db"
    expected_fingerprint = embedding_fingerprint()
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    game_thought_count = _game_seeded_thought_count(db_path)
    conversation_fts = _conversation_fts_summary(db_path)
    memory_maintenance = _memory_maintenance_summary(db_path)
    if game_thought_count <= 0:
        issues.append(
            _issue(
                "missing_game_thoughts",
                "SQLite has no game-seeded thought definitions.",
                BOOTSTRAP_COMMAND,
            )
        )

    if conversation_fts["status"] != "ready":
        issues.append(
            _issue(
                f"conversation_fts_{conversation_fts['status']}",
                conversation_fts["message"],
                BOOTSTRAP_COMMAND,
            )
        )

    if memory_maintenance["status"] != "ready":
        warnings.append(
            _issue(
                f"memory_maintenance_{memory_maintenance['status']}",
                "Memory maintenance has dead, stale, or unreadable durable jobs.",
                ".venv/bin/python scripts/run_memory_maintenance.py",
            )
        )

    stored_fingerprint = _get_runtime_metadata_json(
        db_path, RUNTIME_EMBEDDING_FINGERPRINT_KEY
    )
    if not stored_fingerprint:
        issues.append(
            _issue(
                "missing_embedding_fingerprint",
                "Runtime data has no stored embedding fingerprint.",
                BOOTSTRAP_COMMAND,
            )
        )
    elif stored_fingerprint != expected_fingerprint:
        issues.append(
            _issue(
                "embedding_fingerprint_mismatch",
                "Runtime data was built with a different embedding provider/model.",
                f"{BOOTSTRAP_COMMAND} --force-thought-rebuild",
            )
        )

    client = chromadb.PersistentClient(path=str(chroma_path))
    reference_summary = _collection_summary(
        client,
        REFERENCE_COLLECTION_NAME,
        expected_fingerprint=expected_fingerprint,
        required=True,
    )
    if reference_summary["status"] != "ready":
        issues.append(
            _issue(
                f"thought_reference_corpus_{reference_summary['status']}",
                reference_summary["message"],
                f"{BOOTSTRAP_COMMAND} --force-thought-rebuild",
            )
        )

    skill_dialogues_summary = _collection_summary(
        client,
        SKILL_DIALOGUES_COLLECTION,
        expected_fingerprint=expected_fingerprint,
        required=False,
    )
    if skill_dialogues_summary["status"] != "ready":
        warnings.append(
            _issue(
                f"skill_dialogues_{skill_dialogues_summary['status']}",
                skill_dialogues_summary["message"],
                f"{BOOTSTRAP_COMMAND} --skip-thoughts",
            )
        )

    status = "ready"
    if issues:
        status = "needs_bootstrap"
    elif warnings:
        status = "warning"

    return {
        "status": status,
        "storage": {
            "configured_backend": runtime_store.configured_backend(),
            "runtime_backend": runtime_store.runtime_backend_name(),
            "vector_backend": runtime_store.vector_backend_name(),
        },
        "data_dir": str(data_dir),
        "chroma_path": str(chroma_path),
        "embedding": {
            "expected": expected_fingerprint,
            "stored": stored_fingerprint,
        },
        "sqlite": {
            "game_seeded_thought_definitions": game_thought_count,
            "conversation_fts": conversation_fts,
            "memory_maintenance": memory_maintenance,
        },
        "chroma": {
            REFERENCE_COLLECTION_NAME: reference_summary,
            SKILL_DIALOGUES_COLLECTION: skill_dialogues_summary,
        },
        "issues": issues,
        "warnings": warnings,
    }


def log_runtime_readiness() -> dict[str, Any]:
    report = check_runtime_readiness()
    if report["status"] == "ready":
        logger.info("Runtime data readiness check passed.")
        return report

    logger.warning(
        "Runtime data readiness status=%s issues=%s warnings=%s",
        report["status"],
        report["issues"],
        report["warnings"],
    )
    return report


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _game_seeded_thought_count(db_path: Path) -> int:
    conn = _connect_sqlite(db_path)
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) AS count
            FROM thought_definitions
            WHERE source_type = 'game_seeded'
            """
        ).fetchone()
        return int(row["count"]) if row else 0
    except Exception as exc:
        logger.warning(
            "game-seeded thought count probe degraded code=%s error=%s",
            RUNTIME_DATA_UNREADABLE,
            exc,
        )
        return 0
    finally:
        conn.close()


def _conversation_fts_summary(db_path: Path) -> dict[str, Any]:
    try:
        status = runtime_store.conversation_fts_status(db_path=db_path)
        ready = status["status"] == "ready"
        return {
            "status": status["status"],
            "tokenizer": status["tokenizer"],
            "short_cjk_fallback": status["short_cjk_fallback"],
            "fingerprint": status["stored_fingerprint"],
            "message": (
                "Conversation FTS index is ready."
                if ready
                else "Conversation FTS index is missing, stale, or has not been explicitly rebuilt."
            ),
        }
    except Exception as exc:
        logger.warning(
            "conversation FTS readiness probe degraded code=%s error=%s",
            RUNTIME_DATA_UNREADABLE,
            exc,
        )
        return {
            "status": "unavailable",
            "tokenizer": None,
            "short_cjk_fallback": "canonical_like",
            "fingerprint": None,
            "message": "Conversation FTS readiness could not be read.",
        }


def _memory_maintenance_summary(db_path: Path) -> dict[str, Any]:
    try:
        return runtime_store.memory_maintenance_health(db_path=db_path)
    except Exception as exc:
        logger.warning(
            "memory maintenance readiness probe degraded code=%s error=%s",
            RUNTIME_DATA_UNREADABLE,
            exc,
        )
        return {
            "status": "unavailable",
            "counts": {},
            "oldest_pending_at": None,
            "stale_running": 0,
        }


def _get_runtime_metadata_json(db_path: Path, key: str) -> dict[str, Any] | None:
    conn = _connect_sqlite(db_path)
    try:
        row = conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = ?",
            (key,),
        ).fetchone()
        if not row or not row["value"]:
            return None
        value = str(row["value"])
    except Exception as exc:
        logger.warning(
            "runtime metadata probe degraded code=%s key=%s error=%s",
            RUNTIME_DATA_UNREADABLE,
            key,
            exc,
        )
        return None
    finally:
        conn.close()

    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed runtime metadata JSON for key=%s", key)
        return None
    if not isinstance(decoded, dict):
        return None
    return {str(field): str(field_value) for field, field_value in decoded.items()}


def _collection_summary(
    client: chromadb.PersistentClient,
    name: str,
    *,
    expected_fingerprint: dict[str, str],
    required: bool,
) -> dict[str, Any]:
    try:
        collection = client.get_collection(name)
    except ValueError:
        # Chroma raises ValueError for a missing collection — a normal
        # pre-bootstrap state, not a failure.
        return {
            "status": "missing",
            "count": 0,
            "embedding_fingerprint": None,
            "message": f"Chroma collection {name!r} is missing.",
            "required": required,
        }
    except Exception as exc:
        logger.warning(
            "collection probe degraded code=%s collection=%s error=%s",
            VECTOR_OPERATION_FAILED,
            name,
            exc,
        )
        return {
            "status": "missing",
            "count": 0,
            "embedding_fingerprint": None,
            "message": f"Chroma collection {name!r} probe failed.",
            "required": required,
        }

    count = collection.count()
    metadata = getattr(collection, "metadata", None) or {}
    stored_fingerprint = _decode_fingerprint(
        metadata.get(EMBEDDING_FINGERPRINT_METADATA_KEY)
    )

    if count <= 0:
        return {
            "status": "empty",
            "count": count,
            "embedding_fingerprint": stored_fingerprint,
            "message": f"Chroma collection {name!r} is empty.",
            "required": required,
        }

    if stored_fingerprint != expected_fingerprint:
        return {
            "status": "embedding_mismatch",
            "count": count,
            "embedding_fingerprint": stored_fingerprint,
            "message": f"Chroma collection {name!r} uses a different embedding fingerprint.",
            "required": required,
        }

    return {
        "status": "ready",
        "count": count,
        "embedding_fingerprint": stored_fingerprint,
        "message": "",
        "required": required,
    }


def _decode_fingerprint(value: Any) -> dict[str, str] | None:
    if not value:
        return None
    if isinstance(value, dict):
        return {str(key): str(val) for key, val in value.items()}
    try:
        decoded = json.loads(str(value))
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    return {str(key): str(val) for key, val in decoded.items()}


def _issue(code: str, message: str, action: str) -> dict[str, str]:
    return {
        "code": code,
        "message": message,
        "action": action,
    }
