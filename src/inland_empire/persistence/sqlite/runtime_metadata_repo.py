import json
import logging
from typing import Any

from .connection import get_db

logger = logging.getLogger("InlandEmpire.Database")


def get_runtime_metadata(key: str) -> str | None:
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row["value"]) if row else None
    finally:
        conn.close()


def set_runtime_metadata(key: str, value: str) -> None:
    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO runtime_metadata (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


def get_runtime_metadata_json(key: str) -> dict[str, Any] | None:
    value = get_runtime_metadata(key)
    if not value:
        return None
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed runtime metadata JSON for key=%s", key)
        return None
    return data if isinstance(data, dict) else None


def set_runtime_metadata_json(key: str, value: dict[str, Any]) -> None:
    set_runtime_metadata(key, json.dumps(value, ensure_ascii=False, sort_keys=True))
