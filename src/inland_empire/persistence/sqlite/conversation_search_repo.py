"""Derived FTS5 conversation index with canonical message hydration."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .connection import (
    CONVERSATION_FTS_FINGERPRINT,
    CONVERSATION_FTS_METADATA_KEY,
    CONVERSATION_FTS_TABLE,
    get_db,
)


def conversation_fts_status(*, db_path: str | Path | None = None) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path)) if db_path is not None else get_db()
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (CONVERSATION_FTS_TABLE,),
        ).fetchone()
        triggers = conn.execute(
            """
            SELECT COUNT(*) FROM sqlite_master
            WHERE type = 'trigger' AND name IN (
                'chat_messages_fts_ai', 'chat_messages_fts_ad', 'chat_messages_fts_au'
            )
            """
        ).fetchone()[0]
        metadata = conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = ?",
            (CONVERSATION_FTS_METADATA_KEY,),
        ).fetchone()
        stored = str(metadata[0]) if metadata else None
        ready = bool(table) and int(triggers) == 3 and stored == CONVERSATION_FTS_FINGERPRINT
        return {
            "status": "ready" if ready else "needs_rebuild",
            "available": bool(table),
            "tokenizer": "trigram" if table else None,
            "short_cjk_fallback": "canonical_like",
            "expected_fingerprint": CONVERSATION_FTS_FINGERPRINT,
            "stored_fingerprint": stored,
        }
    except sqlite3.Error as exc:
        return {
            "status": "unavailable",
            "available": False,
            "tokenizer": None,
            "short_cjk_fallback": "canonical_like",
            "expected_fingerprint": CONVERSATION_FTS_FINGERPRINT,
            "stored_fingerprint": None,
            "error": type(exc).__name__,
        }
    finally:
        conn.close()


def rebuild_conversation_fts() -> dict[str, Any]:
    conn = get_db()
    try:
        conn.execute(
            f"INSERT INTO {CONVERSATION_FTS_TABLE}({CONVERSATION_FTS_TABLE}) VALUES ('rebuild')"
        )
        conn.execute(
            """
            INSERT INTO runtime_metadata (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (CONVERSATION_FTS_METADATA_KEY, CONVERSATION_FTS_FINGERPRINT),
        )
        conn.commit()
    finally:
        conn.close()
    return conversation_fts_status()


def _is_short_cjk_query(query: str) -> bool:
    stripped = "".join(char for char in query.strip() if not char.isspace())
    return bool(stripped) and len(stripped) < 3 and all(ord(char) > 127 for char in stripped)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _hydrate_search_rows(rows: Sequence[sqlite3.Row]) -> list[dict[str, Any]]:
    return [
        {
            "message_id": int(row["id"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            "created_at": str(row["created_at"]),
            "score": float(row["score"]),
            "match_reason": str(row["match_reason"]),
        }
        for row in rows
    ]


def search_conversations(
    persona_id: str,
    query: str,
    *,
    roles: Sequence[str] | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    normalized = query.strip()
    if not persona_id or not normalized or limit <= 0:
        return []
    role_values = [role for role in (roles or []) if role in {"user", "assistant"}]
    role_sql = ""
    parameters: list[Any] = [persona_id]
    if role_values:
        role_sql = f" AND m.role IN ({','.join('?' for _ in role_values)})"
        parameters.extend(role_values)

    conn = get_db()
    try:
        if _is_short_cjk_query(normalized):
            parameters.extend([f"%{_escape_like(normalized)}%", limit])
            rows = conn.execute(
                f"""
                SELECT m.id, m.role, m.content, m.created_at,
                       1.0 AS score, 'short_cjk_like' AS match_reason
                FROM chat_messages AS m
                WHERE m.user_id = ? {role_sql} AND m.content LIKE ? ESCAPE '\\'
                ORDER BY m.id DESC LIMIT ?
                """,
                parameters,
            ).fetchall()
            return _hydrate_search_rows(rows)

        if conversation_fts_status()["status"] != "ready":
            return []
        phrase = '"' + normalized.replace('"', '""') + '"'
        parameters.extend([phrase, limit])
        rows = conn.execute(
            f"""
            SELECT m.id, m.role, m.content, m.created_at,
                   -bm25({CONVERSATION_FTS_TABLE}) AS score,
                   'fts_trigram' AS match_reason
            FROM {CONVERSATION_FTS_TABLE}
            JOIN chat_messages AS m ON m.id = {CONVERSATION_FTS_TABLE}.rowid
            WHERE m.user_id = ? {role_sql}
              AND {CONVERSATION_FTS_TABLE} MATCH ?
            ORDER BY bm25({CONVERSATION_FTS_TABLE}), m.id DESC LIMIT ?
            """,
            parameters,
        ).fetchall()
        return _hydrate_search_rows(rows)
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def get_conversation_window(
    persona_id: str,
    anchor_message_id: int,
    *,
    before: int = 3,
    after: int = 3,
) -> list[dict[str, Any]]:
    conn = get_db()
    try:
        anchor = conn.execute(
            "SELECT id FROM chat_messages WHERE user_id = ? AND id = ?",
            (persona_id, anchor_message_id),
        ).fetchone()
        if anchor is None:
            return []
        prior = conn.execute(
            """
            SELECT id, role, content, internal_monologues, env_context, created_at
            FROM chat_messages WHERE user_id = ? AND id < ?
            ORDER BY id DESC LIMIT ?
            """,
            (persona_id, anchor_message_id, max(before, 0)),
        ).fetchall()
        following = conn.execute(
            """
            SELECT id, role, content, internal_monologues, env_context, created_at
            FROM chat_messages WHERE user_id = ? AND id >= ?
            ORDER BY id ASC LIMIT ?
            """,
            (persona_id, anchor_message_id, max(after, 0) + 1),
        ).fetchall()
        rows = list(reversed(prior)) + list(following)
        import json

        return [
            {
                "message_id": int(row["id"]),
                "role": str(row["role"]),
                "content": str(row["content"]),
                "internal_monologues": json.loads(row["internal_monologues"] or "[]"),
                "env_context": json.loads(row["env_context"] or "{}"),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]
    finally:
        conn.close()
