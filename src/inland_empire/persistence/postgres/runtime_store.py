from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from inland_empire.core.psyche_model import (
    BaseAttributes,
    Thought,
    UserProfile,
    UserSkillStats,
)
from inland_empire.persistence.postgres import SCHEMA_PATH
from inland_empire.utils.thought_identity import (
    SEMANTIC_TEXT_VERSION,
    normalize_trigger_semantics,
    stable_thought_id,
)

from .connection import get_db

DB_PATH = "postgres"


def _split_sql_statements(sql: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        current.append(line)
        if stripped.endswith(";"):
            statements.append("\n".join(current).rstrip().rstrip(";"))
            current = []
    if current:
        statements.append("\n".join(current).strip())
    return statements


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return default


def _normalize_state(state: Any) -> str:
    if hasattr(state, "value"):
        state = state.value
    text = str(state or "discovered").strip()
    if "." in text:
        text = text.split(".")[-1]
    return text.lower() or "discovered"


def _normalize_source_type(source_type: Any) -> str:
    value = str(source_type or "").strip().lower()
    if value in {"game_seeded", "game", "seeded"}:
        return "game_seeded"
    return "user_generated"


def derive_is_activatable(state: Any) -> bool:
    return _normalize_state(state) == "internalized"


def init_db() -> None:
    sql = Path(SCHEMA_PATH).read_text(encoding="utf-8")
    with get_db() as conn:
        for statement in _split_sql_statements(sql):
            conn.execute(statement)
        conn.commit()


def create_user(username: str, password_hash: str) -> str:
    user_id = str(uuid4())
    with get_db() as conn:
        try:
            conn.execute(
                "INSERT INTO users (id, username, password_hash) VALUES (%s, %s, %s)",
                (user_id, username, password_hash),
            )
            conn.execute("INSERT INTO user_profiles (user_id) VALUES (%s)", (user_id,))
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise ValueError("Username already exists") from exc
    return user_id


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = %s",
            (username,),
        ).fetchone()


def update_last_login(user_id: str) -> None:
    with get_db() as conn:
        conn.execute("UPDATE users SET last_login_at = now() WHERE id = %s", (user_id,))
        conn.commit()


def save_message(
    user_id: str,
    role: str,
    content: str,
    internal_monologues: list[dict] | None = None,
    env_context: dict | None = None,
) -> int:
    with get_db() as conn:
        row = conn.execute(
            """
            INSERT INTO chat_messages (
                user_id, role, content, internal_monologues, env_context
            ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
            RETURNING id
            """,
            (
                user_id,
                role,
                content,
                _json(internal_monologues or []),
                _json(env_context or {}),
            ),
        ).fetchone()
        conn.commit()
    return int(row["id"])


def _message_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "id": int(row["id"]),
        "role": row["role"],
        "content": row["content"],
        "internal_monologues": _json_loads(row["internal_monologues"], []),
        "env_context": _json_loads(row["env_context"], {}),
    }


def get_chat_history(user_id: str, limit: int = 50, order: str = "ASC") -> list[dict]:
    normalized_order = "DESC" if str(order).upper() == "DESC" else "ASC"
    with get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT id, role, content, internal_monologues, env_context
            FROM chat_messages
            WHERE user_id = %s
            ORDER BY created_at {normalized_order}
            LIMIT %s
            """,
            (user_id, limit),
        ).fetchall()
    return [_message_row(row) for row in rows if row]


def rollback_messages(user_id: str, message_id: int) -> None:
    with get_db() as conn:
        conn.execute(
            "DELETE FROM chat_messages WHERE user_id = %s AND id >= %s",
            (user_id, message_id),
        )
        conn.commit()


def clear_chat_history(user_id: str) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM chat_messages WHERE user_id = %s", (user_id,))
        conn.commit()


def get_message_by_id(user_id: str, message_id: int) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, role, content, internal_monologues, env_context
            FROM chat_messages
            WHERE user_id = %s AND id = %s
            """,
            (user_id, message_id),
        ).fetchone()
    return _message_row(row)


def get_previous_user_message(user_id: str, before_message_id: int) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, role, content, internal_monologues, env_context
            FROM chat_messages
            WHERE user_id = %s AND role = 'user' AND id < %s
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, before_message_id),
        ).fetchone()
    return _message_row(row)


def update_message_content(
    user_id: str, message_id: int, content: str, internal_monologues: list[dict]
) -> None:
    with get_db() as conn:
        conn.execute(
            """
            UPDATE chat_messages
            SET content = %s, internal_monologues = %s::jsonb
            WHERE user_id = %s AND id = %s
            """,
            (content, _json(internal_monologues or []), user_id, message_id),
        )
        conn.commit()


def upsert_thought_definition(
    *,
    thought_definition_id: str,
    source_type: str,
    creator_user_id: str | None,
    name: str,
    english_name: str = "",
    problem: str = "",
    resolution: str = "",
    research_modifiers: dict[str, int] | None = None,
    resolution_modifiers: dict[str, int] | None = None,
    event_buffs: dict[str, dict[str, int]] | None = None,
    narrative_override: str | None = None,
    required_progress: int = 10,
    trigger_semantics: list[str] | None = None,
    semantic_text_version: str = "v1",
    image_prompt: str = "",
    image_url: str | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO thought_definitions (
                thought_definition_id, source_type, creator_user_id, name,
                english_name, problem, resolution, research_modifiers,
                resolution_modifiers, event_buffs, narrative_override,
                required_progress, trigger_semantics, semantic_text_version,
                image_prompt, image_url, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                %s, %s, %s::jsonb, %s, %s, %s, %s
            )
            ON CONFLICT(thought_definition_id) DO UPDATE SET
                source_type = excluded.source_type,
                creator_user_id = excluded.creator_user_id,
                name = excluded.name,
                english_name = excluded.english_name,
                problem = excluded.problem,
                resolution = excluded.resolution,
                research_modifiers = excluded.research_modifiers,
                resolution_modifiers = excluded.resolution_modifiers,
                event_buffs = excluded.event_buffs,
                narrative_override = excluded.narrative_override,
                required_progress = excluded.required_progress,
                trigger_semantics = excluded.trigger_semantics,
                semantic_text_version = excluded.semantic_text_version,
                image_prompt = excluded.image_prompt,
                image_url = excluded.image_url,
                updated_at = excluded.updated_at
            """,
            (
                thought_definition_id,
                source_type,
                creator_user_id,
                name,
                english_name,
                problem,
                resolution,
                _json(research_modifiers or {}),
                _json(resolution_modifiers or {}),
                _json(event_buffs or {}),
                narrative_override,
                required_progress,
                _json(trigger_semantics or []),
                semantic_text_version,
                image_prompt,
                image_url,
                now,
            ),
        )
        conn.commit()


def _deserialize_definition_row(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["research_modifiers"] = _json_loads(row.pop("research_modifiers", {}), {})
    row["resolution_modifiers"] = _json_loads(row.pop("resolution_modifiers", {}), {})
    row["event_buffs"] = _json_loads(row.pop("event_buffs", {}), {})
    row["trigger_semantics"] = _json_loads(row.pop("trigger_semantics", []), [])
    return row


def get_thought_definition(thought_definition_id: str) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM thought_definitions WHERE thought_definition_id = %s",
            (thought_definition_id,),
        ).fetchone()
    return _deserialize_definition_row(row) if row else None


def find_game_seeded_thought_definition(
    *,
    thought_definition_id: str | None = None,
    legacy_id: str | None = None,
    name: str = "",
    english_name: str = "",
) -> dict[str, Any] | None:
    candidate_ids = [
        value
        for value in [thought_definition_id, legacy_id]
        if str(value or "").strip()
    ]
    if name or english_name:
        candidate_ids.append(stable_thought_id(name=name, english_name=english_name))
    with get_db() as conn:
        for candidate_id in dict.fromkeys(candidate_ids):
            row = conn.execute(
                """
                SELECT * FROM thought_definitions
                WHERE thought_definition_id = %s AND source_type = 'game_seeded'
                LIMIT 1
                """,
                (candidate_id,),
            ).fetchone()
            if row:
                return _deserialize_definition_row(row)
        if english_name:
            row = conn.execute(
                """
                SELECT * FROM thought_definitions
                WHERE source_type = 'game_seeded'
                  AND lower(trim(english_name)) = lower(trim(%s))
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (english_name,),
            ).fetchone()
            if row:
                return _deserialize_definition_row(row)
        if name:
            row = conn.execute(
                """
                SELECT * FROM thought_definitions
                WHERE source_type = 'game_seeded'
                  AND lower(trim(name)) = lower(trim(%s))
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (name,),
            ).fetchone()
            if row:
                return _deserialize_definition_row(row)
    return None


def create_user_thought(
    *,
    user_id: str,
    thought_definition_id: str,
    state: Any = "discovered",
    progress: int = 0,
    user_thought_id: str | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    user_thought_id = user_thought_id or f"uth_{uuid4()}"
    normalized_state = _normalize_state(state)
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO user_thoughts (
                user_thought_id, user_id, thought_definition_id, state, progress,
                is_activatable, progress_updated_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_thought_id,
                user_id,
                thought_definition_id,
                normalized_state,
                progress,
                derive_is_activatable(normalized_state),
                now,
                now,
            ),
        )
        conn.commit()
    return user_thought_id


def list_eligible_user_thought_ids(user_id: str) -> list[str]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT user_thought_id
            FROM user_thoughts
            WHERE user_id = %s AND is_activatable = true AND state = 'internalized'
            ORDER BY updated_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [row["user_thought_id"] for row in rows]


def get_runtime_thought_payload(
    user_thought_id: str, user_id: str
) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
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
                td.research_modifiers,
                td.resolution_modifiers,
                td.event_buffs,
                td.narrative_override,
                td.required_progress,
                td.trigger_semantics,
                td.semantic_text_version,
                td.image_prompt,
                td.image_url,
                td.updated_at AS definition_updated_at
            FROM user_thoughts ut
            JOIN thought_definitions td
                ON td.thought_definition_id = ut.thought_definition_id
            WHERE ut.user_thought_id = %s AND ut.user_id = %s
            """,
            (user_thought_id, user_id),
        ).fetchone()
    if not row:
        return None
    payload = dict(row)
    payload["research_modifiers"] = _json_loads(payload["research_modifiers"], {})
    payload["resolution_modifiers"] = _json_loads(payload["resolution_modifiers"], {})
    payload["event_buffs"] = _json_loads(payload["event_buffs"], {})
    payload["trigger_semantics"] = _json_loads(payload["trigger_semantics"], [])
    payload["is_activatable"] = bool(payload["is_activatable"])
    return payload


def list_user_runtime_thought_payloads(user_id: str) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT user_thought_id
            FROM user_thoughts
            WHERE user_id = %s
            ORDER BY updated_at DESC, created_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [
        payload
        for row in rows
        if (payload := get_runtime_thought_payload(row["user_thought_id"], user_id))
    ]


def increment_user_thought_activation(user_thought_id: str, user_id: str) -> None:
    now = datetime.now(timezone.utc)
    with get_db() as conn:
        conn.execute(
            """
            UPDATE user_thoughts
            SET activated_count = activated_count + 1,
                last_activated_at = %s,
                updated_at = %s
            WHERE user_thought_id = %s AND user_id = %s
            """,
            (now, now, user_thought_id, user_id),
        )
        conn.commit()


def set_user_thought_state(
    user_thought_id: str, user_id: str, new_state: Any, progress: int | None = None
) -> None:
    now = datetime.now(timezone.utc)
    normalized_state = _normalize_state(new_state)
    is_activatable = derive_is_activatable(normalized_state)
    with get_db() as conn:
        if progress is None:
            conn.execute(
                """
                UPDATE user_thoughts
                SET state = %s, is_activatable = %s, updated_at = %s
                WHERE user_thought_id = %s AND user_id = %s
                """,
                (normalized_state, is_activatable, now, user_thought_id, user_id),
            )
        else:
            conn.execute(
                """
                UPDATE user_thoughts
                SET state = %s, progress = %s, is_activatable = %s,
                    progress_updated_at = %s, updated_at = %s
                WHERE user_thought_id = %s AND user_id = %s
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


def sync_user_thought_runtime_payloads(
    user_id: str,
    thoughts: list[dict[str, Any]],
    *,
    prune_missing: bool = True,
) -> None:
    now = datetime.now(timezone.utc)
    present_user_thought_ids: set[str] = set()
    with get_db() as conn:
        for thought in thoughts:
            source_type = _normalize_source_type(thought.get("source_type"))
            thought_definition_id = thought.get("thought_definition_id")
            if not thought_definition_id:
                thought_definition_id = (
                    stable_thought_id(
                        name=thought.get("name", ""),
                        english_name=thought.get("english_name", ""),
                    )
                    if source_type == "game_seeded"
                    else f"tdf_{uuid4()}"
                )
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
                trigger_semantics=normalize_trigger_semantics(
                    thought.get("trigger_semantics")
                ),
                semantic_text_version=str(
                    thought.get("semantic_text_version") or SEMANTIC_TEXT_VERSION
                ),
                image_prompt=str(thought.get("image_prompt", "") or ""),
                image_url=thought.get("image_url"),
            )
            user_thought_id = thought.get("user_thought_id")
            if not user_thought_id:
                row = conn.execute(
                    """
                    SELECT user_thought_id
                    FROM user_thoughts
                    WHERE user_id = %s AND thought_definition_id = %s
                    LIMIT 1
                    """,
                    (user_id, thought_definition_id),
                ).fetchone()
                user_thought_id = row["user_thought_id"] if row else f"uth_{uuid4()}"
            state = _normalize_state(thought.get("state", "discovered"))
            progress = int(thought.get("progress", 0) or 0)
            conn.execute(
                """
                INSERT INTO user_thoughts (
                    user_thought_id, user_id, thought_definition_id, state, progress,
                    is_activatable, progress_updated_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(user_thought_id) DO UPDATE SET
                    thought_definition_id = excluded.thought_definition_id,
                    state = excluded.state,
                    progress = excluded.progress,
                    is_activatable = excluded.is_activatable,
                    progress_updated_at = excluded.progress_updated_at,
                    updated_at = excluded.updated_at
                """,
                (
                    user_thought_id,
                    user_id,
                    thought_definition_id,
                    state,
                    progress,
                    derive_is_activatable(state),
                    now,
                    now,
                ),
            )
            present_user_thought_ids.add(user_thought_id)
            thought["user_thought_id"] = user_thought_id
            thought["id"] = user_thought_id

        if prune_missing:
            if present_user_thought_ids:
                conn.execute(
                    """
                    DELETE FROM user_thoughts
                    WHERE user_id = %s AND NOT (user_thought_id = ANY(%s))
                    """,
                    (user_id, list(present_user_thought_ids)),
                )
            else:
                conn.execute("DELETE FROM user_thoughts WHERE user_id = %s", (user_id,))
        conn.commit()


def _payload_to_thought_model(payload: dict[str, Any]) -> Thought:
    return Thought(
        id=payload["user_thought_id"],
        user_thought_id=payload["user_thought_id"],
        thought_definition_id=payload["thought_definition_id"],
        name=payload["name"],
        english_name=payload["english_name"],
        state=payload["state"],
        progress=payload["progress"],
        required_progress=payload["required_progress"],
        problem=payload["problem"],
        resolution=payload["resolution"],
        research_modifiers=payload["research_modifiers"],
        resolution_modifiers=payload["resolution_modifiers"],
        event_buffs=payload["event_buffs"],
        narrative_override=payload["narrative_override"],
        trigger_semantics=payload["trigger_semantics"],
        image_prompt=payload["image_prompt"],
        image_url=payload["image_url"],
        source_type=payload["source_type"],
        semantic_text_version=payload["semantic_text_version"],
        definition_updated_at=payload["definition_updated_at"],
    )


def get_user_profile(user_id: str) -> UserProfile | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM user_profiles WHERE user_id = %s",
            (user_id,),
        ).fetchone()
        if not row:
            try:
                conn.execute(
                    "INSERT INTO user_profiles (user_id) VALUES (%s)", (user_id,)
                )
                conn.commit()
            except Exception:
                conn.rollback()
                return None
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = %s",
                (user_id,),
            ).fetchone()
    if not row:
        return None
    thoughts = [
        _payload_to_thought_model(payload)
        for payload in list_user_runtime_thought_payloads(user_id)
    ]
    skills = [
        UserSkillStats(skill_name=skill_name, **payload)
        for skill_name, payload in list_user_skill_stats(user_id).items()
    ]
    return UserProfile(
        user_id=str(row["user_id"]),
        base_attributes=BaseAttributes(
            intellect=int(row["intellect"] or 3),
            psyche=int(row["psyche"] or 3),
            physique=int(row["physique"] or 3),
            motorics=int(row["motorics"] or 3),
        ),
        thoughts=thoughts,
        skills=skills,
        has_onboarded=bool(row["has_onboarded"]),
    )


def update_user_profile(
    user_id: str,
    base_attributes: BaseAttributes | dict[str, int],
    has_onboarded: bool = True,
) -> None:
    attr_values = (
        base_attributes
        if isinstance(base_attributes, BaseAttributes)
        else BaseAttributes.model_validate(base_attributes)
    )
    with get_db() as conn:
        conn.execute(
            """
            UPDATE user_profiles
            SET intellect = %s, psyche = %s, physique = %s, motorics = %s,
                has_onboarded = %s
            WHERE user_id = %s
            """,
            (
                attr_values.intellect,
                attr_values.psyche,
                attr_values.physique,
                attr_values.motorics,
                has_onboarded,
                user_id,
            ),
        )
        conn.commit()


def update_user_thoughts(user_id: str, thoughts: list[Thought] | list[dict[str, Any]]):
    payloads = [
        thought.model_dump() if isinstance(thought, Thought) else thought
        for thought in thoughts
    ]
    sync_user_thought_runtime_payloads(user_id, payloads)


def list_user_skill_stats(user_id: str) -> dict[str, dict[str, str | int]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT skill_name, activated_count, resonated_count,
                   last_activated_at, last_resonated_at
            FROM user_skills
            WHERE user_id = %s
            ORDER BY skill_name ASC
            """,
            (user_id,),
        ).fetchall()
    skills: dict[str, dict[str, str | int]] = {}
    for row in rows:
        payload: dict[str, str | int] = {
            "activated_count": int(row["activated_count"] or 0),
            "resonated_count": int(row["resonated_count"] or 0),
        }
        if row["last_activated_at"]:
            payload["last_activated_at"] = str(row["last_activated_at"])
        if row["last_resonated_at"]:
            payload["last_resonated_at"] = str(row["last_resonated_at"])
        skills[row["skill_name"]] = payload
    return skills


def upsert_user_skill_stats(
    *,
    user_id: str,
    skill_name: str,
    activated_count: int = 0,
    resonated_count: int = 0,
    last_activated_at: str | None = None,
    last_resonated_at: str | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO user_skills (
                user_id, skill_name, activated_count, resonated_count,
                last_activated_at, last_resonated_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT(user_id, skill_name) DO UPDATE SET
                activated_count = excluded.activated_count,
                resonated_count = excluded.resonated_count,
                last_activated_at = excluded.last_activated_at,
                last_resonated_at = excluded.last_resonated_at,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                skill_name,
                max(int(activated_count or 0), 0),
                max(int(resonated_count or 0), 0),
                last_activated_at,
                last_resonated_at,
                now,
            ),
        )
        conn.commit()


def increment_skill_usage(
    user_id: str, active_skills: list[str] | None, resonated_skill: str | None
) -> None:
    now = datetime.now(timezone.utc)
    with get_db() as conn:
        for skill_name in sorted(set(active_skills or [])):
            if not skill_name:
                continue
            conn.execute(
                """
                INSERT INTO user_skills (
                    user_id, skill_name, activated_count, last_activated_at, updated_at
                ) VALUES (%s, %s, 1, %s, %s)
                ON CONFLICT(user_id, skill_name) DO UPDATE SET
                    activated_count = user_skills.activated_count + 1,
                    last_activated_at = excluded.last_activated_at,
                    updated_at = excluded.updated_at
                """,
                (user_id, skill_name, now, now),
            )
        if resonated_skill:
            conn.execute(
                """
                INSERT INTO user_skills (
                    user_id, skill_name, resonated_count, last_resonated_at, updated_at
                ) VALUES (%s, %s, 1, %s, %s)
                ON CONFLICT(user_id, skill_name) DO UPDATE SET
                    resonated_count = user_skills.resonated_count + 1,
                    last_resonated_at = excluded.last_resonated_at,
                    updated_at = excluded.updated_at
                """,
                (user_id, resonated_skill, now, now),
            )
        conn.commit()


def get_runtime_metadata(key: str) -> str | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = %s",
            (key,),
        ).fetchone()
    if not row:
        return None
    value = row["value"]
    return value if isinstance(value, str) else _json(value)


def set_runtime_metadata(key: str, value: str) -> None:
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO runtime_metadata (key, value, updated_at)
            VALUES (%s, %s::jsonb, now())
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = now()
            """,
            (key, value),
        )
        conn.commit()


def get_runtime_metadata_json(key: str) -> dict[str, Any] | None:
    value = get_runtime_metadata(key)
    if not value:
        return None
    data = _json_loads(value, None)
    return data if isinstance(data, dict) else None


def set_runtime_metadata_json(key: str, value: dict[str, Any]) -> None:
    set_runtime_metadata(key, _json(value))


def upsert_memory_checkpoint_for_user_turn(
    user_id: str,
    user_message_id: int,
    now: datetime,
) -> dict[str, object]:
    now_text = now.isoformat()
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT last_summarized_message_id, pending_user_turns, last_user_message_at
            FROM user_memory_checkpoints
            WHERE user_id = %s
            """,
            (user_id,),
        ).fetchone()
        if row is None:
            previous = get_previous_user_message(
                user_id=user_id,
                before_message_id=user_message_id,
            )
            last_summarized_message_id = int(previous["id"]) if previous else None
            conn.execute(
                """
                INSERT INTO user_memory_checkpoints (
                    user_id, last_summarized_message_id, pending_user_turns,
                    last_user_message_at, updated_at
                ) VALUES (%s, %s, 1, %s, %s)
                """,
                (user_id, last_summarized_message_id, now_text, now_text),
            )
            conn.commit()
            return {
                "pending_user_turns": 1,
                "previous_last_user_message_at": None,
                "last_summarized_message_id": last_summarized_message_id,
            }
        pending = int(row["pending_user_turns"] or 0) + 1
        conn.execute(
            """
            UPDATE user_memory_checkpoints
            SET pending_user_turns = %s, last_user_message_at = %s, updated_at = %s
            WHERE user_id = %s
            """,
            (pending, now_text, now_text, user_id),
        )
        conn.commit()
    return {
        "pending_user_turns": pending,
        "previous_last_user_message_at": row["last_user_message_at"],
        "last_summarized_message_id": row["last_summarized_message_id"],
    }


def list_unsummarized_user_messages(
    user_id: str,
    last_summarized_message_id: int | None,
) -> list[dict[str, object]]:
    if last_summarized_message_id is None:
        query = """
            SELECT id, role, content
            FROM chat_messages
            WHERE user_id = %s AND role = 'user'
            ORDER BY id ASC
        """
        params = (user_id,)
    else:
        query = """
            SELECT id, role, content
            FROM chat_messages
            WHERE user_id = %s AND role = 'user' AND id > %s
            ORDER BY id ASC
        """
        params = (user_id, last_summarized_message_id)
    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return [
        {"id": int(row["id"]), "role": row["role"], "content": row["content"]}
        for row in rows
    ]


def merge_user_memory_candidates(
    user_id: str,
    candidates: list[dict[str, object]],
    now: datetime,
    mode: str,
) -> None:
    # Keep Postgres memory behavior conservative for P0: explicit current entries
    # are inserted, while the richer SQLite supersession logic remains the local
    # development truth until parity is broadened.
    now_text = now.isoformat()
    with get_db() as conn:
        for candidate in candidates:
            value_text = str(candidate.get("value_text") or "").strip()
            if not value_text:
                continue
            memory_class = str(candidate.get("memory_class") or "").strip()
            slot_key = str(candidate.get("slot_key") or "").strip()
            if memory_class not in {"slot", "entry"}:
                memory_class = "slot" if slot_key else "entry"
            topic = "identity" if memory_class == "slot" else str(
                candidate.get("topic") or ""
            ).strip()
            if memory_class == "slot" and slot_key not in {
                "nickname",
                "occupation",
                "location",
            }:
                continue
            if memory_class == "entry" and topic not in {"preference", "life_context"}:
                continue
            memory_id = f"mem_{uuid4()}"
            conn.execute(
                """
                INSERT INTO user_memories (
                    memory_id, user_id, memory_class, slot_key, topic, value_text,
                    detail_text, normalized_value, source_type, confidence,
                    freshness_state, status, first_seen_at, last_seen_at,
                    last_reaffirmed_at, valid_from, created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    'fresh', 'current', %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    memory_id,
                    user_id,
                    memory_class,
                    slot_key or None,
                    topic,
                    value_text,
                    str(candidate.get("detail_text") or ""),
                    str(candidate.get("normalized_value") or value_text.lower()),
                    str(candidate.get("source_type") or "explicit_user_statement"),
                    float(candidate.get("confidence") or 0.92),
                    now_text,
                    now_text,
                    now_text,
                    now_text,
                    now_text,
                    now_text,
                ),
            )
        conn.commit()


def merge_user_memory_slot_candidates(
    user_id: str,
    candidates: list[dict[str, object]],
    now: datetime,
    mode: str,
) -> None:
    merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            candidate
            for candidate in candidates
            if str(candidate.get("memory_class") or "").strip() in {"", "slot"}
            and bool(candidate.get("slot_key"))
        ],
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
    with get_db() as conn:
        conn.execute(
            """
            UPDATE user_memory_checkpoints
            SET last_summarized_message_id = %s,
                pending_user_turns = 0,
                last_summary_completed_at = %s,
                last_idle_flush_at = CASE WHEN %s = 'idle_flush' THEN %s ELSE last_idle_flush_at END,
                updated_at = %s
            WHERE user_id = %s
            """,
            (last_summarized_message_id, now_text, mode, now_text, now_text, user_id),
        )
        conn.commit()


def _memory_rows(query: str, params: tuple[Any, ...]) -> list[dict[str, object]]:
    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def list_current_slot_memories(user_id: str) -> list[dict[str, object]]:
    return _memory_rows(
        """
        SELECT memory_id, slot_key, value_text, topic, normalized_value, source_type,
               confidence, freshness_state, last_reaffirmed_at, status
        FROM user_memories
        WHERE user_id = %s AND memory_class = 'slot' AND status = 'current'
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id,),
    )


def list_slot_memories(user_id: str) -> list[dict[str, object]]:
    return _memory_rows(
        """
        SELECT memory_id, slot_key, value_text, topic, normalized_value, source_type,
               confidence, freshness_state, last_reaffirmed_at, status
        FROM user_memories
        WHERE user_id = %s AND memory_class = 'slot'
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id,),
    )


def list_current_entry_memories(user_id: str) -> list[dict[str, object]]:
    return _memory_rows(
        """
        SELECT memory_id, topic, value_text, detail_text, normalized_value,
               source_type, confidence, freshness_state, last_reaffirmed_at, status
        FROM user_memories
        WHERE user_id = %s AND memory_class = 'entry' AND status = 'current'
        ORDER BY updated_at DESC, created_at DESC
        """,
        (user_id,),
    )


def remove_thought(_user_id: str, _thought_name: str) -> bool:
    return False
