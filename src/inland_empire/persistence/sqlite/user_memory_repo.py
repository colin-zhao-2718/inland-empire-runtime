import re
import uuid
from datetime import datetime, timezone

from .chat_repo import get_previous_user_message
from .connection import get_db

SOURCE_EXPLICIT = "explicit_user_statement"
SOURCE_INFERRED = "high_confidence_multi_turn_inference"
FRESHNESS_FRESH = "fresh"
FRESHNESS_AGING = "aging"
FRESHNESS_STALE = "stale"
STATUS_CURRENT = "current"
STATUS_SUPERSEDED = "superseded"


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _freshness_from_reaffirmed(now: datetime, last_reaffirmed_at: datetime) -> str:
    delta_days = (now - last_reaffirmed_at).days
    if delta_days <= 30:
        return FRESHNESS_FRESH
    if delta_days <= 90:
        return FRESHNESS_AGING
    return FRESHNESS_STALE


def upsert_memory_checkpoint_for_user_turn(
    user_id: str,
    user_message_id: int,
    now: datetime,
) -> dict[str, object]:
    now_text = now.isoformat()
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT last_summarized_message_id, pending_user_turns, last_user_message_at
        FROM user_memory_checkpoints
        WHERE user_id = ?
        """,
        (user_id,),
    )
    row = cursor.fetchone()

    if row is None:
        previous_user_message = get_previous_user_message(
            user_id=user_id,
            before_message_id=user_message_id,
        )
        last_summarized_message_id = (
            int(previous_user_message["id"]) if previous_user_message else None
        )
        cursor.execute(
            """
            INSERT INTO user_memory_checkpoints (
                user_id,
                last_summarized_message_id,
                pending_user_turns,
                last_user_message_at,
                updated_at
            ) VALUES (?, ?, 1, ?, ?)
            """,
            (user_id, last_summarized_message_id, now_text, now_text),
        )
        conn.commit()
        conn.close()
        return {
            "pending_user_turns": 1,
            "previous_last_user_message_at": None,
            "last_summarized_message_id": last_summarized_message_id,
        }

    previous_last_user_message_at = row["last_user_message_at"]
    pending_user_turns = int(row["pending_user_turns"] or 0) + 1

    cursor.execute(
        """
        UPDATE user_memory_checkpoints
        SET
            pending_user_turns = ?,
            last_user_message_at = ?,
            updated_at = ?
        WHERE user_id = ?
        """,
        (pending_user_turns, now_text, now_text, user_id),
    )
    conn.commit()
    conn.close()
    return {
        "pending_user_turns": pending_user_turns,
        "previous_last_user_message_at": previous_last_user_message_at,
        "last_summarized_message_id": row["last_summarized_message_id"],
    }


def list_unsummarized_user_messages(
    user_id: str,
    last_summarized_message_id: int | None,
) -> list[dict[str, object]]:
    conn = get_db()
    cursor = conn.cursor()
    if last_summarized_message_id is None:
        cursor.execute(
            """
            SELECT id, role, content
            FROM chat_messages
            WHERE user_id = ? AND role = 'user'
            ORDER BY id ASC
            """,
            (user_id,),
        )
    else:
        cursor.execute(
            """
            SELECT id, role, content
            FROM chat_messages
            WHERE user_id = ? AND role = 'user' AND id > ?
            ORDER BY id ASC
            """,
            (user_id, last_summarized_message_id),
        )
    rows = cursor.fetchall()
    conn.close()
    return [
        {"id": int(row["id"]), "role": row["role"], "content": row["content"]}
        for row in rows
    ]


def _normalize_memory_value(value_text: str) -> str:
    return re.sub(r"\s+", " ", value_text.strip()).lower()


def _insert_memory_evidence(
    cursor,
    *,
    memory_id: str,
    evidence_message_ids: list[int],
    evidence_excerpt_by_id: dict[int, object],
    now_text: str,
) -> None:
    for message_id in dict.fromkeys(evidence_message_ids):
        cursor.execute(
            """
            SELECT 1
            FROM user_memory_evidence
            WHERE memory_id = ? AND message_id = ?
            LIMIT 1
            """,
            (memory_id, message_id),
        )
        if cursor.fetchone() is not None:
            continue
        excerpt = str(evidence_excerpt_by_id.get(message_id) or "")
        cursor.execute(
            """
            INSERT INTO user_memory_evidence (
                evidence_id,
                memory_id,
                message_id,
                role,
                evidence_type,
                excerpt,
                created_at
            ) VALUES (?, ?, ?, 'user', 'direct_quote', ?, ?)
            """,
            (f"mev_{uuid.uuid4()}", memory_id, message_id, excerpt, now_text),
        )


def _merge_user_memory_candidate(
    cursor,
    *,
    user_id: str,
    candidate: dict[str, object],
    now: datetime,
    now_text: str,
    mode: str,
) -> str | None:
    candidate_memory_class = str(candidate.get("memory_class") or "").strip()
    slot_key = str(candidate.get("slot_key") or "").strip()
    topic = str(candidate.get("topic") or "").strip()
    if candidate_memory_class not in {"slot", "entry"}:
        candidate_memory_class = "slot" if slot_key else "entry"

    value_text = str(candidate.get("value_text") or "").strip()
    if not value_text:
        return None

    normalized_value = str(candidate.get("normalized_value") or "").strip()
    if not normalized_value:
        normalized_value = _normalize_memory_value(value_text)

    confidence = float(candidate.get("confidence") or 0.92)
    source_type = str(candidate.get("source_type") or SOURCE_EXPLICIT)
    evidence_message_ids = [
        int(message_id) for message_id in candidate.get("evidence_message_ids", [])
    ]
    evidence_excerpt_by_id = candidate.get("evidence_excerpt_by_id") or {}
    is_inferred = source_type == SOURCE_INFERRED
    correction_target_id: str | None = None
    if str(candidate.get("candidate_kind") or "") == "correction":
        proposed_target = str(candidate.get("target_memory_id") or "")
        if proposed_target:
            target = cursor.execute(
                """
                SELECT memory_id, memory_class FROM user_memories
                WHERE user_id = ? AND memory_id = ? AND status = ?
                """,
                (user_id, proposed_target, STATUS_CURRENT),
            ).fetchone()
            if (
                target is not None
                and str(target["memory_class"]) == candidate_memory_class
            ):
                correction_target_id = str(target["memory_id"])
            else:
                return None

    if mode == "idle_flush" and is_inferred:
        return None
    if (
        candidate_memory_class == "entry"
        and is_inferred
        and len(set(evidence_message_ids)) < 2
    ):
        return None

    if candidate_memory_class == "slot":
        if slot_key not in {"nickname", "occupation", "location"}:
            return
        topic = "identity"
        detail_text = ""
        current_lookup = (
            """
            SELECT memory_id, normalized_value, confidence, last_reaffirmed_at,
                   detail_text, value_text, source_type
            FROM user_memories
            WHERE user_id = ? AND status = ? AND memory_class = 'slot' AND slot_key = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (user_id, STATUS_CURRENT, slot_key),
        )
    else:
        if topic not in {"preference", "life_context", "interaction_preference"}:
            return
        slot_key = ""
        detail_text = str(candidate.get("detail_text") or "").strip()
        current_lookup = (
            """
            SELECT memory_id, normalized_value, confidence, last_reaffirmed_at,
                   detail_text, value_text, topic, source_type
            FROM user_memories
            WHERE user_id = ? AND status = ? AND memory_class = 'entry'
              AND topic = ? AND normalized_value = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (user_id, STATUS_CURRENT, topic, normalized_value),
        )

    query, params = current_lookup
    cursor.execute(query, params)
    current = cursor.fetchone()

    if current and is_inferred and str(current["source_type"] or "") == SOURCE_EXPLICIT:
        return

    if current and str(current["normalized_value"]) == normalized_value:
        freshness_state = _freshness_from_reaffirmed(now, now)
        upgraded_to_explicit = (
            candidate_memory_class == "entry"
            and str(current["source_type"] or "") == SOURCE_INFERRED
            and source_type == SOURCE_EXPLICIT
        )
        updated_source_type = (
            source_type if upgraded_to_explicit else str(current["source_type"] or source_type)
        )
        updated_value_text = value_text if upgraded_to_explicit else str(
            current["value_text"] or value_text
        )
        updated_detail_text = detail_text if upgraded_to_explicit else str(
            current["detail_text"] or detail_text
        )
        updated_confidence = confidence if upgraded_to_explicit else max(
            float(current["confidence"]),
            confidence,
        )
        cursor.execute(
            """
            UPDATE user_memories
            SET
                last_seen_at = ?,
                last_reaffirmed_at = ?,
                freshness_state = ?,
                source_type = ?,
                value_text = ?,
                detail_text = ?,
                confidence = ?,
                updated_at = ?
            WHERE memory_id = ?
            """,
            (
                now_text,
                now_text,
                freshness_state,
                updated_source_type,
                updated_value_text,
                updated_detail_text,
                updated_confidence,
                now_text,
                current["memory_id"],
            ),
        )
        target_memory_id = current["memory_id"]
    else:
        new_memory_id = f"mem_{uuid.uuid4()}"
        freshness_state = _freshness_from_reaffirmed(now, now)

        superseded_memory_id = correction_target_id
        if superseded_memory_id is None and current and candidate_memory_class == "slot":
            superseded_memory_id = str(current["memory_id"])
        if superseded_memory_id:
            cursor.execute(
                """
                UPDATE user_memories
                SET
                    status = ?,
                    valid_to = ?,
                    superseded_at = ?,
                    superseded_by_memory_id = ?,
                    updated_at = ?
                WHERE memory_id = ?
                """,
                (
                    STATUS_SUPERSEDED,
                    now_text,
                    now_text,
                    new_memory_id,
                    now_text,
                    superseded_memory_id,
                ),
            )

        cursor.execute(
            """
            INSERT INTO user_memories (
                memory_id,
                user_id,
                memory_class,
                slot_key,
                topic,
                value_text,
                detail_text,
                normalized_value,
                source_type,
                confidence,
                freshness_state,
                status,
                first_seen_at,
                last_seen_at,
                last_reaffirmed_at,
                valid_from,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'current', ?, ?, ?, ?, ?, ?)
            """,
            (
                new_memory_id,
                user_id,
                candidate_memory_class,
                slot_key or None,
                topic,
                value_text,
                detail_text,
                normalized_value,
                source_type,
                confidence,
                freshness_state,
                now_text,
                now_text,
                now_text,
                now_text,
                now_text,
                now_text,
            ),
        )
        target_memory_id = new_memory_id

    _insert_memory_evidence(
        cursor,
        memory_id=target_memory_id,
        evidence_message_ids=evidence_message_ids,
        evidence_excerpt_by_id=evidence_excerpt_by_id,
        now_text=now_text,
    )
    return str(target_memory_id)


def merge_user_memory_candidates(
    user_id: str,
    candidates: list[dict[str, object]],
    now: datetime,
    mode: str,
) -> None:
    if not candidates:
        return

    now_text = now.isoformat()
    sorted_candidates = sorted(
        candidates,
        key=lambda item: min(
            [int(message_id) for message_id in item.get("evidence_message_ids", [])]
            or [0]
        ),
    )
    conn = get_db()
    cursor = conn.cursor()

    for candidate in sorted_candidates:
        _merge_user_memory_candidate(
            cursor,
            user_id=user_id,
            candidate=candidate,
            now=now,
            now_text=now_text,
            mode=mode,
        )

    conn.commit()
    conn.close()


def merge_user_memory_slot_candidates(
    user_id: str,
    candidates: list[dict[str, object]],
    now: datetime,
    mode: str,
) -> None:
    slot_candidates = [
        candidate
        for candidate in candidates
        if str(candidate.get("memory_class") or "").strip() in {"", "slot"}
        and bool(candidate.get("slot_key"))
    ]
    merge_user_memory_candidates(
        user_id=user_id,
        candidates=slot_candidates,
        now=now,
        mode=mode,
    )


def mark_memory_window_summarized(
    user_id: str,
    last_summarized_message_id: int,
    now: datetime,
    mode: str,
) -> None:
    now_text = now.isoformat()
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        UPDATE user_memory_checkpoints
        SET
            last_summarized_message_id = ?,
            pending_user_turns = 0,
            last_summary_completed_at = ?,
            last_idle_flush_at = CASE
                WHEN ? = 'idle_flush' THEN ?
                ELSE last_idle_flush_at
            END,
            updated_at = ?
        WHERE user_id = ?
        """,
        (last_summarized_message_id, now_text, mode, now_text, now_text, user_id),
    )
    conn.commit()
    conn.close()


def list_current_slot_memories(user_id: str) -> list[dict[str, object]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            memory_id,
            slot_key,
            value_text,
            topic,
            normalized_value,
            source_type,
            confidence,
            freshness_state,
            last_reaffirmed_at,
            status
        FROM user_memories
        WHERE user_id = ? AND memory_class = 'slot' AND status = ?
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id, STATUS_CURRENT),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "memory_id": row["memory_id"],
            "slot_key": row["slot_key"],
            "value_text": row["value_text"],
            "topic": row["topic"],
            "normalized_value": row["normalized_value"],
            "source_type": row["source_type"],
            "confidence": float(row["confidence"]),
            "freshness_state": row["freshness_state"],
            "last_reaffirmed_at": row["last_reaffirmed_at"],
            "status": row["status"],
        }
        for row in rows
    ]


def list_slot_memories(user_id: str) -> list[dict[str, object]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            memory_id,
            slot_key,
            value_text,
            topic,
            normalized_value,
            source_type,
            confidence,
            freshness_state,
            last_reaffirmed_at,
            status
        FROM user_memories
        WHERE user_id = ? AND memory_class = 'slot'
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "memory_id": row["memory_id"],
            "slot_key": row["slot_key"],
            "value_text": row["value_text"],
            "topic": row["topic"],
            "normalized_value": row["normalized_value"],
            "source_type": row["source_type"],
            "confidence": float(row["confidence"]),
            "freshness_state": row["freshness_state"],
            "last_reaffirmed_at": row["last_reaffirmed_at"],
            "status": row["status"],
        }
        for row in rows
    ]


def list_current_entry_memories(user_id: str) -> list[dict[str, object]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            memory_id,
            topic,
            value_text,
            detail_text,
            normalized_value,
            source_type,
            confidence,
            freshness_state,
            last_reaffirmed_at,
            status
        FROM user_memories
        WHERE user_id = ? AND memory_class = 'entry' AND status = ?
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id, STATUS_CURRENT),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "memory_id": row["memory_id"],
            "topic": row["topic"],
            "value_text": row["value_text"],
            "detail_text": row["detail_text"],
            "normalized_value": row["normalized_value"],
            "source_type": row["source_type"],
            "confidence": float(row["confidence"]),
            "freshness_state": row["freshness_state"],
            "last_reaffirmed_at": row["last_reaffirmed_at"],
            "status": row["status"],
        }
        for row in rows
    ]
