"""Seeded demo persona that has lived for a year.

One command brings a stranger from clone to "wow" without real LLM calls
(docs/product_direction.md §3, §7.6): the persona owns thoughts in different
states (one discovered, one ~80% researched, one already internalized), has a
memory history, and carries real skill usage stats.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from inland_empire.persistence import runtime_store as database
from inland_empire.persistence.sqlite.connection import get_db

DEMO_PERSONA_NAME = "demo"

# Bump when the canonical demo state changes; run_reference_demo resets to it.
DEMO_STATE_VERSION = "2026-08-15.2"


class DemoPersonaOwnershipError(RuntimeError):
    """Raised when the demo username exists but is not demo-owned."""


def _ownership_key(user_id: str) -> str:
    return f"demo:owned_persona:{user_id}"


DEMO_ATTRIBUTES = {
    "intellect": 4,
    "psyche": 5,
    "physique": 3,
    "motorics": 4,
}

DEMO_THOUGHTS = [
    {
        "thought_definition_id": "tdf_demo_tide",
        "name": "潮汐来信",
        "english_name": "Letters from the Tide",
        "state": "discovered",
        "progress": 0,
        "required_progress": 10,
        "triggers": ["潮汐", "信", "海面"],
        "problem": "海面每隔一段时间就会送来一封没有署名的信。",
        "resolution": "你终于打开其中一封，发现信里只有一句：该回去了。",
    },
    {
        "thought_definition_id": "tdf_demo_lighthouse",
        "name": "灯塔守望",
        "english_name": "Lighthouse Vigil",
        "state": "researching",
        "progress": 8,
        "required_progress": 10,
        "triggers": ["灯塔", "夜航", "海雾"],
        "problem": "夜航的船总在雾里看见一座灯塔，但地图上不存在。",
        "resolution": "灯塔不是用来靠岸的，是用来提醒你：有人一直在等你返航。",
    },
    {
        "thought_definition_id": "tdf_demo_door",
        "name": "门后的声音",
        "english_name": "The Voice Behind the Door",
        "state": "internalized",
        "progress": 10,
        "required_progress": 10,
        "triggers": ["门", "钥匙", "走廊"],
        "problem": "走廊尽头那扇门后总有人低声叫你，但你从未打开过。",
        "resolution": "门后的声音其实来自你离开前没有说完的那句话。",
    },
]

DEMO_SKILL_STATS = {
    "Inland Empire": {"activated_count": 14, "resonated_count": 6},
    "Logic": {"activated_count": 9, "resonated_count": 2},
    "Volition": {"activated_count": 11, "resonated_count": 3},
    "Shivers": {"activated_count": 7, "resonated_count": 2},
    "Empathy": {"activated_count": 8, "resonated_count": 1},
}

DEMO_HISTORY = [
    (
        "user",
        "搬来这座滨海小城的第三年，我负责夜班电台接线，凌晨总是很安静。",
    ),
    (
        "assistant",
        "（Inland Empire 的声音在电流底噪里轻轻接了一句）安静是海在替谁守着时间。",
    ),
    (
        "user",
        "去年冬天在海边等过人，没等到，但学会了看雾。",
    ),
    (
        "assistant",
        "（Volition）没等到的人也会变成雾的一部分，让你后来认得出每一场海雾。",
    ),
]

DEMO_MEMORIES = [
    {
        "memory_class": "slot",
        "slot_key": "city",
        "topic": "city",
        "value_text": "滨海小城",
        "detail_text": "第三年，夜班电台接线员",
        "source_type": "explicit_user_statement",
        "confidence": 1.0,
    },
    {
        "memory_class": "slot",
        "slot_key": "occupation",
        "topic": "occupation",
        "value_text": "夜班电台接线员",
        "detail_text": "凌晨值班，擅长听海风里的杂音",
        "source_type": "explicit_user_statement",
        "confidence": 1.0,
    },
    {
        "memory_class": "entry",
        "slot_key": None,
        "topic": "未等到的告别",
        "value_text": "去年冬天在海边等过一个人，没等到。",
        "detail_text": "从那以后学会了辨认海雾和季节风。",
        "source_type": "explicit_user_statement",
        "confidence": 0.95,
    },
]


def _upsert_demo_thought_definitions(store) -> None:
    """Keep explicit demo-owned definitions current without resetting progress."""
    for thought in DEMO_THOUGHTS:
        store.upsert_thought_definition(
            thought_definition_id=thought["thought_definition_id"],
            source_type="game_seeded",
            creator_user_id=None,
            name=thought["name"],
            english_name=thought["english_name"],
            problem=thought["problem"],
            resolution=thought["resolution"],
            research_modifiers={},
            resolution_modifiers={},
            event_buffs={},
            narrative_override=None,
            required_progress=thought["required_progress"],
            trigger_semantics=thought["triggers"],
            semantic_text_version="v1",
            image_prompt="",
            image_url=None,
        )


def ensure_demo_persona(db=None) -> str:
    """Create (idempotently) the seeded demo persona; return canonical user id."""
    store = db or database
    existing = store.get_user_by_username(DEMO_PERSONA_NAME)
    if existing is not None:
        user_id = _row_id(existing)
        if store.get_runtime_metadata(_ownership_key(user_id)) is None:
            raise DemoPersonaOwnershipError(
                "The 'demo' username already exists but is not the seeded demo "
                "persona; refusing to adopt or reset it. Rename or remove that "
                "persona, or run the demo under a different username."
            )
        _upsert_demo_thought_definitions(store)
        return user_id

    import hashlib
    import secrets

    salt = secrets.token_bytes(16)
    password_hash = (
        "pbkdf2_sha256$100000$"
        + salt.hex()
        + "$"
        + hashlib.pbkdf2_hmac("sha256", b"demo", salt, 100000).hex()
    )
    user_id = store.create_user(DEMO_PERSONA_NAME, password_hash)
    store.set_runtime_metadata(_ownership_key(user_id), "1")
    store.update_user_profile(user_id, DEMO_ATTRIBUTES, has_onboarded=True)

    now = datetime.now(timezone.utc)
    _upsert_demo_thought_definitions(store)
    for thought in DEMO_THOUGHTS:
        store.create_user_thought(
            user_id=user_id,
            thought_definition_id=thought["thought_definition_id"],
            state=thought["state"],
            progress=thought["progress"],
        )

    for skill_name, stats in DEMO_SKILL_STATS.items():
        store.upsert_user_skill_stats(
            user_id=user_id,
            skill_name=skill_name,
            activated_count=stats["activated_count"],
            resonated_count=stats["resonated_count"],
            last_activated_at=(now - timedelta(days=1)).isoformat(),
            last_resonated_at=(now - timedelta(days=2)).isoformat(),
        )

    for role, content in DEMO_HISTORY:
        store.save_message(user_id, role, content, env_context={"source": "demo-seed"})

    _seed_memories(user_id)
    return user_id


def _seed_memories(user_id: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    try:
        for memory in DEMO_MEMORIES:
            memory_id = "mem_demo_" + str(memory["slot_key"] or memory["topic"])
            conn.execute(
                """
                INSERT INTO user_memories (
                    memory_id, user_id, memory_class, slot_key, topic, value_text,
                    detail_text, normalized_value, source_type, confidence,
                    freshness_state, status, first_seen_at, last_seen_at,
                    last_reaffirmed_at, valid_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    memory["memory_class"],
                    memory.get("slot_key"),
                    memory["topic"],
                    memory["value_text"],
                    memory["detail_text"],
                    memory["value_text"],
                    memory["source_type"],
                    memory["confidence"],
                    "fresh",
                    "current",
                    now,
                    now,
                    now,
                    now,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def _row_id(row) -> str:
    return str(row["id"])


def reset_demo_state(user_id: str, db=None) -> None:
    """Reset the demo persona to its canonical lived-for-a-year state.

    Demo-owned provisioning (not a runtime graph effect): ``ie demo`` must be
    deterministic across reruns, so each tour starts from the same seeded
    thoughts, skill stats, history, and memories. This intentionally updates
    demo thought progress/state directly — it is an explicit seed/reset
    operation, not the runtime effect path governed by the single-writer rule.
    """
    store = db or database
    if store.get_runtime_metadata(_ownership_key(user_id)) is None:
        raise DemoPersonaOwnershipError(
            "Refusing to reset: the demo persona is not marked as demo-owned."
        )

    definition_ids = [t["thought_definition_id"] for t in DEMO_THOUGHTS]
    with get_db() as conn:
        placeholders = ",".join("?" for _ in definition_ids)
        # Recreate demo-owned thought rows through the provisioning insert path
        # (single-writer rule: existing progression is never mutated in place).
        conn.execute(
            f"DELETE FROM user_thoughts WHERE user_id = ? "
            f"AND thought_definition_id IN ({placeholders})",
            (user_id, *definition_ids),
        )
        conn.execute(
            "DELETE FROM thought_internalization_events WHERE user_id = ?", (user_id,)
        )
        conn.execute(
            "DELETE FROM user_memory_checkpoints WHERE user_id = ?", (user_id,)
        )
        conn.commit()

    for thought in DEMO_THOUGHTS:
        store.create_user_thought(
            user_id=user_id,
            thought_definition_id=thought["thought_definition_id"],
            state=thought["state"],
            progress=thought["progress"],
        )

    for skill_name, stats in DEMO_SKILL_STATS.items():
        store.upsert_user_skill_stats(
            user_id=user_id,
            skill_name=skill_name,
            activated_count=stats["activated_count"],
            resonated_count=stats["resonated_count"],
            last_activated_at=(
                datetime.now(timezone.utc) - timedelta(days=1)
            ).isoformat(),
            last_resonated_at=(
                datetime.now(timezone.utc) - timedelta(days=2)
            ).isoformat(),
        )

    store.clear_chat_history(user_id)
    for role, content in DEMO_HISTORY:
        store.save_message(user_id, role, content, env_context={"source": "demo-seed"})

    with get_db() as conn:
        conn.execute("DELETE FROM user_memories WHERE user_id = ?", (user_id,))
        conn.commit()
    _seed_memories(user_id)

    store.set_runtime_metadata(f"demo:state_version:{user_id}", DEMO_STATE_VERSION)
