"""Candidate, audit, current-state, and user memory-control repository."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from inland_empire.memory_runtime.write_policy import decide_memory_candidate

from .connection import get_db
from .user_memory_repo import _merge_user_memory_candidate


def _now(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current if current.tzinfo else current.replace(tzinfo=timezone.utc)


def _audit(
    cursor,
    *,
    user_id: str,
    action: str,
    actor: str,
    reason: str,
    now_text: str,
    candidate_id: str | None = None,
    memory_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    cursor.execute(
        """
        INSERT INTO memory_audit_log (
            audit_id, user_id, candidate_id, memory_id, action,
            actor, reason, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            f"maud_{uuid.uuid4()}",
            user_id,
            candidate_id,
            memory_id,
            action,
            actor,
            reason,
            json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
            now_text,
        ),
    )


def _state_ttl(candidate: dict[str, Any]) -> timedelta:
    scope = str(candidate.get("scope") or "day")
    return {
        "turn": timedelta(hours=1),
        "conversation": timedelta(hours=8),
        "day": timedelta(days=1),
        "week": timedelta(days=7),
    }.get(scope, timedelta(days=1))


def _insert_current_state(cursor, user_id: str, candidate: dict[str, Any], now: datetime) -> str:
    state_id = f"mrs_{uuid.uuid4()}"
    now_text = now.isoformat()
    valid_until = now + _state_ttl(candidate)
    scope = str(candidate.get("scope") or "day")
    if scope not in {"turn", "conversation", "day", "week"}:
        scope = "day"
    cursor.execute(
        """
        INSERT INTO current_relational_state (
            state_id, user_id, state_type, value_text, scope, confidence,
            evidence_message_ids_json, promotable_to_durable, observed_at,
            valid_until, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            state_id,
            user_id,
            str(candidate.get("state_type") or candidate.get("topic") or "current_context"),
            str(candidate.get("value_text") or ""),
            scope,
            float(candidate.get("confidence") or 0.8),
            json.dumps(candidate.get("evidence_message_ids") or []),
            int(bool(candidate.get("promotable_to_durable", False))),
            now_text,
            valid_until.isoformat(),
            now_text,
            now_text,
        ),
    )
    return state_id


def stage_memory_candidates(
    user_id: str,
    candidates: list[dict[str, Any]],
    *,
    now: datetime,
    mode: str,
    provider_fingerprint: dict[str, Any] | None = None,
    actor: str = "policy",
    decision_reason: str = "",
) -> list[dict[str, Any]]:
    current = _now(now)
    now_text = current.isoformat()
    outcomes: list[dict[str, Any]] = []
    conn = get_db()
    cursor = conn.cursor()
    try:
        for candidate in candidates:
            candidate_id = f"mcand_{uuid.uuid4()}"
            durability = str(candidate.get("durability") or "durable")
            if durability not in {"transient", "provisional", "durable"}:
                durability = "provisional"
            subject_type = str(candidate.get("subject_type") or "user")
            if subject_type not in {"user", "third_party", "quoted_content", "unknown"}:
                subject_type = "unknown"
            generalization_risk = str(candidate.get("generalization_risk") or "low")
            if generalization_risk not in {"low", "medium", "high"}:
                generalization_risk = "high"
            governed_candidate = {
                **candidate,
                "durability": durability,
                "subject_type": subject_type,
                "generalization_risk": generalization_risk,
            }
            decision = decide_memory_candidate(governed_candidate)
            status = {
                "commit": "committed",
                "pending_review": "pending_review",
                "store_transient": "committed",
                "discard": "discarded_by_policy",
            }[decision.action]
            memory_id: str | None = None
            state_id: str | None = None
            if decision.action == "commit":
                memory_id = _merge_user_memory_candidate(
                    cursor,
                    user_id=user_id,
                    candidate=governed_candidate,
                    now=current,
                    now_text=now_text,
                    mode=mode,
                )
                if memory_id is None:
                    status = "discarded_by_policy"
            elif decision.action == "store_transient":
                state_id = _insert_current_state(
                    cursor, user_id, governed_candidate, current
                )

            cursor.execute(
                """
                INSERT INTO memory_candidates (
                    candidate_id, user_id, candidate_kind, payload_json,
                    durability, subject_type, sensitivity, generalization_risk,
                    proposed_action, status, policy_reason, decision_actor,
                    decided_at, committed_memory_id, extraction_mode,
                    provider_fingerprint_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    user_id,
                    str(candidate.get("candidate_kind") or "memory"),
                    json.dumps(governed_candidate, ensure_ascii=False, sort_keys=True),
                    durability,
                    subject_type,
                    str(candidate.get("sensitivity") or "normal"),
                    generalization_risk,
                    str(candidate.get("proposed_action") or "add"),
                    status,
                    decision.reason,
                    actor if status != "pending_review" else None,
                    now_text if status != "pending_review" else None,
                    memory_id,
                    mode,
                    json.dumps(provider_fingerprint or {}, sort_keys=True),
                    now_text,
                    now_text,
                ),
            )
            _audit(
                cursor,
                user_id=user_id,
                candidate_id=candidate_id,
                memory_id=memory_id,
                action=status,
                actor=actor,
                reason=decision_reason or decision.reason,
                now_text=now_text,
                details={"state_id": state_id} if state_id else None,
            )
            outcomes.append(
                {
                    "candidate_id": candidate_id,
                    "status": status,
                    "reason": decision.reason,
                    "memory_id": memory_id,
                    "state_id": state_id,
                }
            )
        conn.commit()
        return outcomes
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_memory_candidates(user_id: str, *, status: str = "pending_review") -> list[dict[str, Any]]:
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT * FROM memory_candidates
            WHERE user_id = ? AND status = ? ORDER BY created_at ASC
            """,
            (user_id, status),
        ).fetchall()
        return [
            {
                **dict(row),
                "payload": json.loads(row["payload_json"]),
                "provider_fingerprint": json.loads(row["provider_fingerprint_json"]),
            }
            for row in rows
        ]
    finally:
        conn.close()


def decide_pending_memory_candidate(
    user_id: str,
    candidate_id: str,
    *,
    approve: bool,
    actor: str = "user",
    reason: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    current = _now(now)
    now_text = current.isoformat()
    conn = get_db()
    cursor = conn.cursor()
    try:
        row = cursor.execute(
            """
            SELECT * FROM memory_candidates
            WHERE candidate_id = ? AND user_id = ? AND status = 'pending_review'
            """,
            (candidate_id, user_id),
        ).fetchone()
        if row is None:
            raise ValueError("Pending memory candidate not found")
        memory_id: str | None = None
        status = "rejected"
        if approve:
            payload = json.loads(row["payload_json"])
            payload["evidence_excerpt_by_id"] = {
                int(message_id): excerpt
                for message_id, excerpt in (
                    payload.get("evidence_excerpt_by_id") or {}
                ).items()
            }
            memory_id = _merge_user_memory_candidate(
                cursor,
                user_id=user_id,
                candidate=payload,
                now=current,
                now_text=now_text,
                mode="approved_review",
            )
            if memory_id is None:
                raise ValueError("Approved candidate could not be committed")
            status = "committed"
        cursor.execute(
            """
            UPDATE memory_candidates SET status = ?, decision_actor = ?,
                decided_at = ?, committed_memory_id = ?, updated_at = ?
            WHERE candidate_id = ? AND user_id = ?
            """,
            (status, actor, now_text, memory_id, now_text, candidate_id, user_id),
        )
        _audit(
            cursor,
            user_id=user_id,
            candidate_id=candidate_id,
            memory_id=memory_id,
            action=status,
            actor=actor,
            reason=reason or status,
            now_text=now_text,
        )
        conn.commit()
        return {"candidate_id": candidate_id, "status": status, "memory_id": memory_id}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_active_relational_state(user_id: str, *, now: datetime) -> list[dict[str, Any]]:
    now_text = _now(now).isoformat()
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT * FROM current_relational_state
            WHERE user_id = ? AND cleared_at IS NULL AND valid_until > ?
            ORDER BY observed_at DESC
            """,
            (user_id, now_text),
        ).fetchall()
        return [
            {
                **dict(row),
                "evidence_message_ids": json.loads(row["evidence_message_ids_json"]),
            }
            for row in rows
        ]
    finally:
        conn.close()


def clear_relational_state(
    user_id: str, state_id: str, *, now: datetime | None = None
) -> bool:
    now_text = _now(now).isoformat()
    conn = get_db()
    try:
        cursor = conn.execute(
            """
            UPDATE current_relational_state SET cleared_at = ?, updated_at = ?
            WHERE user_id = ? AND state_id = ? AND cleared_at IS NULL
            """,
            (now_text, now_text, user_id, state_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()


def inspect_user_memory(user_id: str, memory_id: str) -> dict[str, Any] | None:
    conn = get_db()
    try:
        memory = conn.execute(
            "SELECT * FROM user_memories WHERE user_id = ? AND memory_id = ?",
            (user_id, memory_id),
        ).fetchone()
        if memory is None:
            return None
        evidence = conn.execute(
            """
            SELECT evidence_id, message_id, role, evidence_type, excerpt, created_at
            FROM user_memory_evidence WHERE memory_id = ? ORDER BY created_at ASC
            """,
            (memory_id,),
        ).fetchall()
        return {**dict(memory), "evidence": [dict(row) for row in evidence]}
    finally:
        conn.close()


def list_memory_audit(
    user_id: str, *, memory_id: str | None = None
) -> list[dict[str, Any]]:
    conn = get_db()
    try:
        if memory_id is None:
            rows = conn.execute(
                """
                SELECT * FROM memory_audit_log
                WHERE user_id = ? ORDER BY created_at ASC
                """,
                (user_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM memory_audit_log
                WHERE user_id = ? AND memory_id = ? ORDER BY created_at ASC
                """,
                (user_id, memory_id),
            ).fetchall()
        return [
            {**dict(row), "details": json.loads(row["details_json"])} for row in rows
        ]
    finally:
        conn.close()


def retract_user_memory(
    user_id: str,
    memory_id: str,
    *,
    actor: str = "user",
    reason: str = "",
    now: datetime | None = None,
) -> bool:
    now_text = _now(now).isoformat()
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            UPDATE user_memories SET status = 'retracted', valid_to = ?, updated_at = ?
            WHERE user_id = ? AND memory_id = ? AND status = 'current'
            """,
            (now_text, now_text, user_id, memory_id),
        )
        changed = cursor.rowcount == 1
        if changed:
            _audit(
                cursor,
                user_id=user_id,
                memory_id=memory_id,
                action="retracted",
                actor=actor,
                reason=reason,
                now_text=now_text,
            )
        conn.commit()
        return changed
    finally:
        conn.close()


def correct_user_memory(
    user_id: str,
    memory_id: str,
    new_value_text: str,
    *,
    actor: str = "user",
    reason: str = "explicit user correction",
    now: datetime | None = None,
) -> dict[str, Any]:
    current = _now(now)
    original = inspect_user_memory(user_id, memory_id)
    if original is None or original.get("status") != "current":
        raise ValueError("Current memory not found")
    value = new_value_text.strip()
    if not value:
        raise ValueError("Corrected memory value must not be empty")
    candidate = {
        "candidate_kind": "correction",
        "memory_class": original["memory_class"],
        "slot_key": original["slot_key"],
        "topic": original["topic"],
        "value_text": value,
        "detail_text": "",
        "normalized_value": " ".join(value.lower().split()),
        "source_type": "explicit_user_statement",
        "confidence": 1.0,
        "durability": "durable",
        "subject_type": "user",
        "sensitivity": "normal",
        "generalization_risk": "low",
        "proposed_action": "supersede",
        "target_memory_id": memory_id,
        "evidence_message_ids": [],
        "evidence_excerpt_by_id": {},
    }
    outcome = stage_memory_candidates(
        user_id,
        [candidate],
        now=current,
        mode="user_correction",
        actor=actor,
        decision_reason=reason,
    )[0]
    new_memory_id = outcome.get("memory_id")
    if outcome["status"] != "committed" or not new_memory_id:
        raise ValueError("Correction could not be committed")
    return outcome


def delete_user_memory(user_id: str, memory_id: str) -> bool:
    conn = get_db()
    cursor = conn.cursor()
    try:
        owned = cursor.execute(
            "SELECT 1 FROM user_memories WHERE user_id = ? AND memory_id = ?",
            (user_id, memory_id),
        ).fetchone()
        if owned is None:
            return False
        cursor.execute(
            "DELETE FROM user_memory_evidence WHERE memory_id = ?", (memory_id,)
        )
        cursor.execute(
            "DELETE FROM user_memories WHERE user_id = ? AND memory_id = ?",
            (user_id, memory_id),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def delete_all_user_memory_data(user_id: str) -> dict[str, int]:
    """Delete semantic/current/candidate/audit memory, not canonical chat history."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        memory_ids = [
            row[0]
            for row in cursor.execute(
                "SELECT memory_id FROM user_memories WHERE user_id = ?", (user_id,)
            ).fetchall()
        ]
        evidence_deleted = 0
        if memory_ids:
            placeholders = ",".join("?" for _ in memory_ids)
            evidence_deleted = cursor.execute(
                f"DELETE FROM user_memory_evidence WHERE memory_id IN ({placeholders})",
                memory_ids,
            ).rowcount
        counts = {
            "evidence": evidence_deleted,
            "memories": cursor.execute(
                "DELETE FROM user_memories WHERE user_id = ?", (user_id,)
            ).rowcount,
            "candidates": cursor.execute(
                "DELETE FROM memory_candidates WHERE user_id = ?", (user_id,)
            ).rowcount,
            "current_state": cursor.execute(
                "DELETE FROM current_relational_state WHERE user_id = ?", (user_id,)
            ).rowcount,
            "audit": cursor.execute(
                "DELETE FROM memory_audit_log WHERE user_id = ?", (user_id,)
            ).rowcount,
        }
        conn.commit()
        return counts
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
