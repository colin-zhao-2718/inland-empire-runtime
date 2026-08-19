"""Durable, leased queue for best-effort memory maintenance."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .connection import get_db


def _utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current if current.tzinfo else current.replace(tzinfo=timezone.utc)


def enqueue_memory_maintenance_job(
    user_id: str,
    user_message_id: int,
    assistant_message_id: int | None,
    *,
    source: dict[str, Any],
    now: datetime | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    current = _utc(now)
    now_text = current.isoformat()
    conn = get_db()
    try:
        job_id = f"mjob_{uuid.uuid4()}"
        conn.execute(
            """
            INSERT INTO memory_maintenance_jobs (
                job_id, user_id, user_message_id, assistant_message_id,
                source_json, status, max_attempts, available_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
            ON CONFLICT(user_message_id) DO NOTHING
            """,
            (
                job_id,
                user_id,
                user_message_id,
                assistant_message_id,
                json.dumps(source, ensure_ascii=False, sort_keys=True),
                max(max_attempts, 1),
                now_text,
                now_text,
                now_text,
            ),
        )
        row = conn.execute(
            """
            SELECT job_id, status, attempt_count, max_attempts
            FROM memory_maintenance_jobs WHERE user_message_id = ?
            """,
            (user_message_id,),
        ).fetchone()
        conn.commit()
        return dict(row)
    finally:
        conn.close()


def save_turn_with_memory_job(
    user_id: str,
    user_content: str,
    assistant_content: str,
    *,
    assistant_monologues: list[dict[str, Any]],
    env_context: dict[str, Any],
    now: datetime | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Atomically persist both messages and the durable maintenance work item."""
    current = _utc(now)
    now_text = current.isoformat()
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute(
            """
            INSERT INTO chat_messages (
                user_id, role, content, internal_monologues, env_context
            ) VALUES (?, 'user', ?, '[]', ?)
            """,
            (user_id, user_content, json.dumps(env_context, ensure_ascii=False)),
        )
        user_message_id = int(cursor.lastrowid)
        cursor.execute(
            """
            INSERT INTO chat_messages (
                user_id, role, content, internal_monologues, env_context
            ) VALUES (?, 'assistant', ?, ?, ?)
            """,
            (
                user_id,
                assistant_content,
                json.dumps(assistant_monologues or [], ensure_ascii=False),
                json.dumps(env_context, ensure_ascii=False),
            ),
        )
        assistant_message_id = int(cursor.lastrowid)
        job_id = f"mjob_{uuid.uuid4()}"
        cursor.execute(
            """
            INSERT INTO memory_maintenance_jobs (
                job_id, user_id, user_message_id, assistant_message_id,
                source_json, status, max_attempts, available_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
            """,
            (
                job_id,
                user_id,
                user_message_id,
                assistant_message_id,
                json.dumps(env_context, ensure_ascii=False, sort_keys=True),
                max(max_attempts, 1),
                now_text,
                now_text,
                now_text,
            ),
        )
        conn.commit()
        return {
            "user_message_id": user_message_id,
            "assistant_message_id": assistant_message_id,
            "job_id": job_id,
            "status": "pending",
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def claim_memory_maintenance_job(
    worker_id: str,
    *,
    now: datetime | None = None,
    lease_seconds: float = 60.0,
) -> dict[str, Any] | None:
    current = _utc(now)
    now_text = current.isoformat()
    lease_expires = (current + timedelta(seconds=max(lease_seconds, 1.0))).isoformat()
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute(
            """
            UPDATE memory_maintenance_jobs
            SET status = 'retry_wait', lease_owner = NULL, lease_expires_at = NULL,
                available_at = ?, last_error_code = 'LEASE_EXPIRED',
                last_error_type = 'WorkerLeaseExpired', updated_at = ?
            WHERE status = 'running' AND lease_expires_at <= ?
            """,
            (now_text, now_text, now_text),
        )
        row = cursor.execute(
            """
            SELECT job.* FROM memory_maintenance_jobs AS job
            WHERE job.status IN ('pending', 'retry_wait')
              AND job.available_at <= ?
              AND job.attempt_count < job.max_attempts
              AND NOT EXISTS (
                  SELECT 1 FROM memory_maintenance_jobs AS earlier
                  WHERE earlier.user_id = job.user_id
                    AND earlier.status IN ('pending', 'running', 'retry_wait')
                    AND earlier.user_message_id < job.user_message_id
              )
            ORDER BY job.created_at ASC, job.user_message_id ASC
            LIMIT 1
            """,
            (now_text,),
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        cursor.execute(
            """
            UPDATE memory_maintenance_jobs
            SET status = 'running', attempt_count = attempt_count + 1,
                lease_owner = ?, lease_expires_at = ?, started_at = COALESCE(started_at, ?),
                updated_at = ?
            WHERE job_id = ? AND status IN ('pending', 'retry_wait')
            """,
            (worker_id, lease_expires, now_text, now_text, row["job_id"]),
        )
        claimed = cursor.execute(
            "SELECT * FROM memory_maintenance_jobs WHERE job_id = ?",
            (row["job_id"],),
        ).fetchone()
        conn.commit()
        result = dict(claimed)
        result["source"] = json.loads(result.pop("source_json") or "{}")
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def complete_memory_maintenance_job(
    job_id: str,
    worker_id: str,
    *,
    result: dict[str, Any],
    now: datetime | None = None,
) -> bool:
    now_text = _utc(now).isoformat()
    conn = get_db()
    try:
        cursor = conn.execute(
            """
            UPDATE memory_maintenance_jobs
            SET status = 'succeeded', result_json = ?, completed_at = ?,
                lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
            WHERE job_id = ? AND status = 'running' AND lease_owner = ?
            """,
            (json.dumps(result, sort_keys=True), now_text, now_text, job_id, worker_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()


def fail_memory_maintenance_job(
    job_id: str,
    worker_id: str,
    *,
    error_code: str,
    error_type: str,
    now: datetime | None = None,
    retry_base_seconds: float = 5.0,
) -> dict[str, Any]:
    current = _utc(now)
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN IMMEDIATE")
        row = cursor.execute(
            """
            SELECT attempt_count, max_attempts FROM memory_maintenance_jobs
            WHERE job_id = ? AND status = 'running' AND lease_owner = ?
            """,
            (job_id, worker_id),
        ).fetchone()
        if row is None:
            conn.commit()
            return {"job_id": job_id, "status": "not_owned"}
        exhausted = int(row["attempt_count"]) >= int(row["max_attempts"])
        status = "dead" if exhausted else "retry_wait"
        delay = retry_base_seconds * (2 ** max(int(row["attempt_count"]) - 1, 0))
        available_at = current if exhausted else current + timedelta(seconds=delay)
        cursor.execute(
            """
            UPDATE memory_maintenance_jobs
            SET status = ?, available_at = ?, lease_owner = NULL,
                lease_expires_at = NULL, last_error_code = ?, last_error_type = ?,
                completed_at = CASE WHEN ? = 'dead' THEN ? ELSE NULL END,
                updated_at = ? WHERE job_id = ?
            """,
            (
                status,
                available_at.isoformat(),
                error_code,
                error_type,
                status,
                current.isoformat(),
                current.isoformat(),
                job_id,
            ),
        )
        conn.commit()
        return {"job_id": job_id, "status": status, "available_at": available_at.isoformat()}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def memory_maintenance_health(
    *, now: datetime | None = None, db_path: str | Path | None = None
) -> dict[str, Any]:
    now_text = _utc(now).isoformat()
    if db_path is None:
        conn = get_db()
    else:
        import sqlite3

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS count FROM memory_maintenance_jobs GROUP BY status"
        ).fetchall()
        counts = {str(row["status"]): int(row["count"]) for row in rows}
        oldest = conn.execute(
            """
            SELECT created_at FROM memory_maintenance_jobs
            WHERE status IN ('pending', 'retry_wait') ORDER BY created_at ASC LIMIT 1
            """
        ).fetchone()
        stale_running = conn.execute(
            """
            SELECT COUNT(*) FROM memory_maintenance_jobs
            WHERE status = 'running' AND lease_expires_at <= ?
            """,
            (now_text,),
        ).fetchone()[0]
        return {
            "status": "degraded" if counts.get("dead", 0) or stale_running else "ready",
            "counts": counts,
            "oldest_pending_at": str(oldest[0]) if oldest else None,
            "stale_running": int(stale_running),
        }
    finally:
        conn.close()
