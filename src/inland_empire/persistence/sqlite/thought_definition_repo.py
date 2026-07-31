import json
from datetime import datetime, timezone
from typing import Any

from inland_empire.utils.thought_identity import stable_thought_id

from .connection import get_db

KNOWN_GAME_THOUGHT_NAME_ALIASES = {
    "载誉而归": "低击掌",
    "居高临下": "高击掌",
    "强健身体教练": "强身健体教练",
    "卡拉斯·马佐夫的自杀": "卡斯特·马佐夫的自杀",
    "粪便体积压缩机粪便体积压缩机": "粪便体积压缩机",
}


def _normalize_display_name_variant(name: str) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    return text.replace("（", "(").replace("）", ")").replace(" ", "").lower()


def _candidate_lookup_names(name: str) -> list[str]:
    raw_name = str(name or "").strip()
    if not raw_name:
        return []

    candidates = [raw_name]
    alias_target = KNOWN_GAME_THOUGHT_NAME_ALIASES.get(raw_name)
    if alias_target and alias_target not in candidates:
        candidates.append(alias_target)
    return candidates


def get_thought_definition(thought_definition_id: str) -> dict[str, Any] | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM thought_definitions WHERE thought_definition_id = ?",
        (thought_definition_id,),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return _deserialize_definition_row(dict(row))


def find_game_seeded_thought_definition(
    *,
    thought_definition_id: str | None = None,
    legacy_id: str | None = None,
    name: str = "",
    english_name: str = "",
) -> dict[str, Any] | None:
    candidate_ids = []
    for raw_value in [thought_definition_id, legacy_id]:
        value = str(raw_value or "").strip()
        if value:
            candidate_ids.append(value)

    normalized_name = str(name or "").strip()
    normalized_english_name = str(english_name or "").strip()
    candidate_names = _candidate_lookup_names(normalized_name)
    if normalized_name or normalized_english_name:
        candidate_ids.append(
            stable_thought_id(
                name=normalized_name,
                english_name=normalized_english_name,
            )
        )

    conn = get_db()
    cursor = conn.cursor()
    try:
        for candidate_id in dict.fromkeys(candidate_ids):
            cursor.execute(
                """
                SELECT *
                FROM thought_definitions
                WHERE thought_definition_id = ? AND source_type = 'game_seeded'
                LIMIT 1
                """,
                (candidate_id,),
            )
            row = cursor.fetchone()
            if row:
                return _deserialize_definition_row(dict(row))

        if normalized_english_name:
            cursor.execute(
                """
                SELECT *
                FROM thought_definitions
                WHERE source_type = 'game_seeded'
                  AND LOWER(TRIM(english_name)) = LOWER(TRIM(?))
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (normalized_english_name,),
            )
            row = cursor.fetchone()
            if row:
                return _deserialize_definition_row(dict(row))

        for candidate_name in candidate_names or (
            [normalized_name] if normalized_name else []
        ):
            cursor.execute(
                """
                SELECT *
                FROM thought_definitions
                WHERE source_type = 'game_seeded'
                  AND LOWER(TRIM(name)) = LOWER(TRIM(?))
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (candidate_name,),
            )
            row = cursor.fetchone()
            if row:
                return _deserialize_definition_row(dict(row))

        normalized_candidates = {
            _normalize_display_name_variant(candidate_name)
            for candidate_name in (
                candidate_names or ([normalized_name] if normalized_name else [])
            )
            if _normalize_display_name_variant(candidate_name)
        }
        if normalized_candidates:
            cursor.execute(
                """
                SELECT *
                FROM thought_definitions
                WHERE source_type = 'game_seeded'
                ORDER BY updated_at DESC
                """
            )
            for row in cursor.fetchall():
                row_dict = dict(row)
                if (
                    _normalize_display_name_variant(row_dict.get("name", ""))
                    in normalized_candidates
                ):
                    return _deserialize_definition_row(row_dict)
    finally:
        conn.close()

    return None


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
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO thought_definitions (
            thought_definition_id,
            source_type,
            creator_user_id,
            name,
            english_name,
            problem,
            resolution,
            research_modifiers_json,
            resolution_modifiers_json,
            event_buffs_json,
            narrative_override,
            required_progress,
            trigger_semantics_json,
            semantic_text_version,
            image_prompt,
            image_url,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(thought_definition_id) DO UPDATE SET
            source_type = excluded.source_type,
            creator_user_id = excluded.creator_user_id,
            name = excluded.name,
            english_name = excluded.english_name,
            problem = excluded.problem,
            resolution = excluded.resolution,
            research_modifiers_json = excluded.research_modifiers_json,
            resolution_modifiers_json = excluded.resolution_modifiers_json,
            event_buffs_json = excluded.event_buffs_json,
            narrative_override = excluded.narrative_override,
            required_progress = excluded.required_progress,
            trigger_semantics_json = excluded.trigger_semantics_json,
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
            json.dumps(research_modifiers or {}, ensure_ascii=False),
            json.dumps(resolution_modifiers or {}, ensure_ascii=False),
            json.dumps(event_buffs or {}, ensure_ascii=False),
            narrative_override,
            required_progress,
            json.dumps(trigger_semantics or [], ensure_ascii=False),
            semantic_text_version,
            image_prompt,
            image_url,
            now,
        ),
    )
    conn.commit()
    conn.close()


def _deserialize_definition_row(row: dict[str, Any]) -> dict[str, Any]:
    row["research_modifiers"] = json.loads(row.pop("research_modifiers_json", "{}"))
    row["resolution_modifiers"] = json.loads(row.pop("resolution_modifiers_json", "{}"))
    row["event_buffs"] = json.loads(row.pop("event_buffs_json", "{}"))
    row["trigger_semantics"] = json.loads(row.pop("trigger_semantics_json", "[]"))
    return row
