import json
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from inland_empire.utils.thought_identity import (
    SEMANTIC_TEXT_VERSION,
    normalize_trigger_semantics,
    stable_thought_id,
)

from .connection import get_db
from .thought_definition_repo import upsert_thought_definition


def _normalize_state(state: Any) -> str:
    if hasattr(state, "value"):
        state = state.value
    text = str(state or "discovered").strip()
    if "." in text:
        text = text.split(".")[-1]
    return text.lower() or "discovered"


def _normalize_source_type(source_type: Any) -> str:
    value = str(source_type or "").strip().lower()
    if value == "game_seeded":
        return "game_seeded"
    if value == "user_generated":
        return "user_generated"
    if value in {"game", "seeded"}:
        return "game_seeded"
    if value in {"user", "dynamic", "user_specific"}:
        return "user_generated"
    return "user_generated"


def _normalize_trigger_semantics(value: Any) -> list[str]:
    return normalize_trigger_semantics(value)


def derive_is_activatable(state: Any) -> bool:
    return _normalize_state(state) == "internalized"


def create_user_thought(
    *,
    user_id: str,
    thought_definition_id: str,
    state: Any = "discovered",
    progress: int = 0,
    user_thought_id: str | None = None,
) -> str:
    now = datetime.now(timezone.utc).isoformat()
    user_thought_id = user_thought_id or f"uth_{uuid4()}"
    normalized_state = _normalize_state(state)
    is_activatable = 1 if derive_is_activatable(normalized_state) else 0

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO user_thoughts (
            user_thought_id,
            user_id,
            thought_definition_id,
            state,
            progress,
            is_activatable,
            progress_updated_at,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_thought_id,
            user_id,
            thought_definition_id,
            normalized_state,
            progress,
            is_activatable,
            now,
            now,
        ),
    )
    conn.commit()
    conn.close()
    return user_thought_id


def list_eligible_user_thought_ids(user_id: str) -> list[str]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT user_thought_id
        FROM user_thoughts
        WHERE user_id = ? AND is_activatable = 1 AND state = 'internalized'
        ORDER BY updated_at DESC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [row["user_thought_id"] for row in rows]


def get_runtime_thought_payload(
    user_thought_id: str, user_id: str
) -> dict[str, Any] | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            ut.user_thought_id,
            ut.user_id,
            ut.state,
            ut.progress,
            ut.is_activatable,
            ut.activated_count,
            ut.last_activated_at,
            ut.progress_updated_at,
            ut.updated_at AS user_thought_updated_at,
            td.thought_definition_id,
            td.source_type,
            td.name,
            td.english_name,
            td.problem,
            td.resolution,
            td.research_modifiers_json,
            td.resolution_modifiers_json,
            td.event_buffs_json,
            td.narrative_override,
            td.required_progress,
            td.trigger_semantics_json,
            td.semantic_text_version,
            td.image_prompt,
            td.image_url,
            td.updated_at AS definition_updated_at
        FROM user_thoughts ut
        JOIN thought_definitions td
            ON td.thought_definition_id = ut.thought_definition_id
        WHERE ut.user_thought_id = ? AND ut.user_id = ?
        """,
        (user_thought_id, user_id),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None

    payload = dict(row)
    payload["research_modifiers"] = json.loads(
        payload.pop("research_modifiers_json", "{}")
    )
    payload["resolution_modifiers"] = json.loads(
        payload.pop("resolution_modifiers_json", "{}")
    )
    payload["event_buffs"] = json.loads(payload.pop("event_buffs_json", "{}"))
    payload["trigger_semantics"] = json.loads(
        payload.pop("trigger_semantics_json", "[]")
    )
    payload["is_activatable"] = bool(payload["is_activatable"])
    return payload


def list_user_runtime_thought_payloads(user_id: str) -> list[dict[str, Any]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT ut.user_thought_id
        FROM user_thoughts ut
        WHERE ut.user_id = ?
        ORDER BY ut.updated_at DESC, ut.created_at DESC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()

    payloads: list[dict[str, Any]] = []
    for row in rows:
        payload = get_runtime_thought_payload(row["user_thought_id"], user_id)
        if payload:
            payloads.append(payload)
    return payloads


def increment_user_thought_activation(
    user_thought_id: str,
    user_id: str,
    idempotency_key: str | None = None,
) -> dict[str, str]:
    """Increment activation count, deduplicated when *idempotency_key* is given.

    The applied-effect marker is claimed FIRST (INSERT OR IGNORE) inside the
    same transaction as the increment: only the transaction that wins the
    claim may apply, and a rollback rolls the claim back too — so concurrent
    replays can never apply twice (docs/product_direction.md §7.1c).
    """
    now = datetime.now(timezone.utc).isoformat()
    metadata_key = f"applied_effect:{idempotency_key}" if idempotency_key else None
    conn = get_db()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if metadata_key:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO runtime_metadata (key, value) VALUES (?, ?)
                """,
                (metadata_key, "applied"),
            )
            if cursor.rowcount == 0:
                conn.rollback()
                conn.close()
                return {"status": "already_applied"}
        conn.execute(
            """
            UPDATE user_thoughts
            SET activated_count = activated_count + 1,
                last_activated_at = ?,
                updated_at = ?
            WHERE user_thought_id = ? AND user_id = ?
            """,
            (now, now, user_thought_id, user_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        conn.close()
        raise
    conn.close()
    return {"status": "applied"}


def set_user_thought_state(
    user_thought_id: str, user_id: str, new_state: Any, progress: int | None = None
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    normalized_state = _normalize_state(new_state)
    is_activatable = 1 if derive_is_activatable(normalized_state) else 0
    conn = get_db()
    cursor = conn.cursor()
    if progress is None:
        cursor.execute(
            """
            UPDATE user_thoughts
            SET state = ?,
                is_activatable = ?,
                updated_at = ?
            WHERE user_thought_id = ? AND user_id = ?
            """,
            (normalized_state, is_activatable, now, user_thought_id, user_id),
        )
    else:
        cursor.execute(
            """
            UPDATE user_thoughts
            SET state = ?,
                progress = ?,
                is_activatable = ?,
                progress_updated_at = ?,
                updated_at = ?
            WHERE user_thought_id = ? AND user_id = ?
            """,
            (
                normalized_state,
                progress,
                is_activatable,
                now,
                now,
                user_thought_id,
                user_id,
            ),
        )
    conn.commit()
    conn.close()


def sync_user_thought_runtime_payloads(
    user_id: str,
    thoughts: list[dict[str, Any]],
    *,
    prune_missing: bool = True,
) -> None:
    now = datetime.now(timezone.utc).isoformat()

    for thought in thoughts:
        source_type = _normalize_source_type(thought.get("source_type"))
        thought_definition_id = thought.get("thought_definition_id")
        if not thought_definition_id:
            if source_type == "game_seeded":
                thought_definition_id = thought.get("id") or stable_thought_id(
                    name=thought.get("name", ""),
                    english_name=thought.get("english_name", ""),
                )
            else:
                thought_definition_id = f"tdf_{uuid4()}"

        upsert_thought_definition(
            thought_definition_id=thought_definition_id,
            source_type=source_type,
            creator_user_id=user_id if source_type == "user_generated" else None,
            name=str(thought.get("name", "")).strip(),
            english_name=str(thought.get("english_name", "") or "").strip(),
            problem=str(thought.get("problem", "") or ""),
            resolution=str(thought.get("resolution", "") or ""),
            research_modifiers=dict(thought.get("research_modifiers") or {}),
            resolution_modifiers=dict(thought.get("resolution_modifiers") or {}),
            event_buffs=dict(thought.get("event_buffs") or {}),
            narrative_override=thought.get("narrative_override"),
            required_progress=int(thought.get("required_progress", 10) or 10),
            trigger_semantics=_normalize_trigger_semantics(
                thought.get("trigger_semantics")
            ),
            semantic_text_version=str(
                thought.get("semantic_text_version") or SEMANTIC_TEXT_VERSION
            ),
            image_prompt=str(thought.get("image_prompt", "") or ""),
            image_url=thought.get("image_url"),
        )
        thought["thought_definition_id"] = thought_definition_id
        thought["source_type"] = source_type
        thought["semantic_text_version"] = (
            thought.get("semantic_text_version") or SEMANTIC_TEXT_VERSION
        )

    conn = get_db()
    cursor = conn.cursor()
    present_user_thought_ids: set[str] = set()

    for thought in thoughts:
        thought_definition_id = thought["thought_definition_id"]

        user_thought_id = thought.get("user_thought_id")
        if not user_thought_id:
            cursor.execute(
                """
                SELECT user_thought_id
                FROM user_thoughts
                WHERE user_id = ? AND thought_definition_id = ?
                LIMIT 1
                """,
                (user_id, thought_definition_id),
            )
            row = cursor.fetchone()
            user_thought_id = row["user_thought_id"] if row else f"uth_{uuid4()}"

        state = _normalize_state(thought.get("state", "discovered"))
        progress = int(thought.get("progress", 0) or 0)
        is_activatable = 1 if derive_is_activatable(state) else 0
        # Single-writer rule (see docs/product_direction.md §7.1b): snapshots may
        # INSERT new rows, but an existing row's progress/state/is_activatable are
        # owned exclusively by the atomic advance_thought_research effect. The
        # ON CONFLICT update therefore never overwrites those fields.
        cursor.execute(
            """
            INSERT INTO user_thoughts (
                user_thought_id,
                user_id,
                thought_definition_id,
                state,
                progress,
                is_activatable,
                progress_updated_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_thought_id) DO UPDATE SET
                thought_definition_id = excluded.thought_definition_id,
                updated_at = excluded.updated_at
            """,
            (
                user_thought_id,
                user_id,
                thought_definition_id,
                state,
                progress,
                is_activatable,
                now,
                now,
            ),
        )
        present_user_thought_ids.add(user_thought_id)
        thought["user_thought_id"] = user_thought_id
        thought["id"] = user_thought_id

    if prune_missing:
        if present_user_thought_ids:
            placeholders = ", ".join("?" for _ in present_user_thought_ids)
            cursor.execute(
                f"""
                DELETE FROM user_thoughts
                WHERE user_id = ? AND user_thought_id NOT IN ({placeholders})
                """,
                (user_id, *sorted(present_user_thought_ids)),
            )
        else:
            cursor.execute("DELETE FROM user_thoughts WHERE user_id = ?", (user_id,))

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Research resonance (tracer bullet) — docs/product_direction.md §7.1
#
# progress/state/is_activatable are written ONLY through advance_thought_research
# (single writer). The pending internalization event is created in the same
# transaction, so progress can never advance without its transition event.
# ---------------------------------------------------------------------------


def list_researching_user_thought_ids(user_id: str) -> list[str]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT user_thought_id
        FROM user_thoughts
        WHERE user_id = ? AND state = 'researching' AND is_activatable = 0
        ORDER BY updated_at DESC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [row["user_thought_id"] for row in rows]


def advance_thought_research(
    user_id: str,
    user_thought_id: str,
    amount: int = 1,
    idempotency_key: str | None = None,
) -> dict[str, Any] | None:
    """Atomically advance one researching thought.

    One transaction: read current progress -> +amount -> if threshold reached,
    switch state to internalized and create the pending internalization event.
    The applied-effect marker (when *idempotency_key* is given) is claimed
    FIRST (INSERT OR IGNORE) inside the same transaction: only the transaction
    that wins the claim may advance, and a rollback rolls the claim back too —
    so concurrent replays can never advance twice.

    Returns the resulting state, or None when the thought does not exist or is
    not researching (a no-op, not an error).
    """
    amount = max(1, int(amount or 1))
    now = datetime.now(timezone.utc).isoformat()
    metadata_key = f"applied_effect:{idempotency_key}" if idempotency_key else None
    conn = get_db()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if metadata_key:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO runtime_metadata (key, value) VALUES (?, ?)
                """,
                (metadata_key, "applied"),
            )
            if cursor.rowcount == 0:
                conn.rollback()
                conn.close()
                return {"status": "already_applied"}
        row = conn.execute(
            """
            SELECT ut.state, ut.progress, td.required_progress, td.name
            FROM user_thoughts ut
            JOIN thought_definitions td
                ON td.thought_definition_id = ut.thought_definition_id
            WHERE ut.user_thought_id = ? AND ut.user_id = ?
            """,
            (user_thought_id, user_id),
        ).fetchone()
        if row is None or _normalize_state(row["state"]) != "researching":
            conn.rollback()
            conn.close()
            return None

        new_progress = int(row["progress"] or 0) + amount
        required_progress = int(row["required_progress"] or 10)
        internalized = new_progress >= required_progress

        event_id: str | None = None
        if internalized:
            new_state = "internalized"
            is_activatable = 1
            event_id = f"evt_{uuid4()}"
            conn.execute(
                """
                INSERT INTO thought_internalization_events (
                    event_id, user_id, user_thought_id, thought_name, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (event_id, user_id, user_thought_id, str(row["name"] or ""), now),
            )
        else:
            new_state = "researching"
            is_activatable = 0

        conn.execute(
            """
            UPDATE user_thoughts
            SET progress = ?,
                state = ?,
                is_activatable = ?,
                progress_updated_at = ?,
                updated_at = ?
            WHERE user_thought_id = ? AND user_id = ?
            """,
            (
                new_progress,
                new_state,
                is_activatable,
                now,
                now,
                user_thought_id,
                user_id,
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        conn.close()
        raise
    conn.close()
    return {
        "user_thought_id": user_thought_id,
        "progress": new_progress,
        "state": new_state,
        "internalized": internalized,
        "required_progress": required_progress,
        "event_id": event_id,
        "status": "applied",
    }


def list_pending_internalization_events(user_id: str) -> list[dict[str, Any]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT event_id, user_thought_id, thought_name, created_at
        FROM thought_internalization_events
        WHERE user_id = ? AND acknowledged_at IS NULL
        ORDER BY created_at ASC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def acknowledge_internalization_events(
    user_id: str, event_ids: list[str]
) -> None:
    if not event_ids:
        return
    now = datetime.now(timezone.utc).isoformat()
    placeholders = ", ".join("?" for _ in event_ids)
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        f"""
        UPDATE thought_internalization_events
        SET acknowledged_at = ?
        WHERE user_id = ? AND event_id IN ({placeholders})
        """,
        (now, user_id, *event_ids),
    )
    conn.commit()
    conn.close()
