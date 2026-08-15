import logging
from typing import Any

from inland_empire.core.psyche_model import (
    BaseAttributes,
    Thought,
    UserProfile,
    UserSkillStats,
)

from .connection import get_db
from .user_skill_repo import (
    increment_skill_usage as increment_skill_usage_v2,
)
from .user_skill_repo import (
    list_user_skill_stats,
)
from .user_thought_repo import (
    list_user_runtime_thought_payloads,
    sync_user_thought_runtime_payloads,
)

logger = logging.getLogger("InlandEmpire.Database")


def get_user_profile(user_id: str) -> UserProfile | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()

    if not row:
        # Only auto-create the profile for a user that actually exists in
        # `users`. SQLite runs without FK enforcement by default, so an
        # unconditional INSERT would fabricate a phantom profile for an
        # unknown persona and defeat SessionNotFoundError.
        user_exists = cursor.execute(
            "SELECT 1 FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if user_exists is None:
            conn.close()
            return None
        logger.warning(f"⚠️ 用户 {user_id} 缺失 Profile，正在尝试自动补全...")
        try:
            cursor.execute("INSERT INTO user_profiles (user_id) VALUES (?)", (user_id,))
            conn.commit()
            cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
        except Exception as e:
            logger.error(f"❌ 自动补全 Profile 失败: {e}")
            conn.close()
            return None

    conn.close()
    if not row:
        return None

    thought_payloads = list_user_runtime_thought_payloads(user_id)
    thoughts = [_payload_to_thought_model(p) for p in thought_payloads]

    skill_payloads = list_user_skill_stats(user_id)
    skills = [
        UserSkillStats(skill_name=skill_name, **payload)
        for skill_name, payload in skill_payloads.items()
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
):
    if isinstance(base_attributes, BaseAttributes):
        attr_values = base_attributes
    else:
        attr_values = BaseAttributes.model_validate(base_attributes)

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE user_profiles
        SET intellect = ?, psyche = ?, physique = ?, motorics = ?,
            has_onboarded = ?
        WHERE user_id = ?
    """,
        (
            attr_values.intellect,
            attr_values.psyche,
            attr_values.physique,
            attr_values.motorics,
            1 if has_onboarded else 0,
            user_id,
        ),
    )
    conn.commit()
    conn.close()


def update_user_thoughts(user_id: str, thoughts: list[Thought] | list[dict[str, Any]]):
    payloads = [
        thought.model_dump() if isinstance(thought, Thought) else thought
        for thought in thoughts
    ]
    sync_user_thought_runtime_payloads(user_id, payloads)


def increment_skill_usage(
    user_id: str, active_skills: list[str] | None, resonated_skill: str | None
):
    increment_skill_usage_v2(user_id, active_skills, resonated_skill)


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
