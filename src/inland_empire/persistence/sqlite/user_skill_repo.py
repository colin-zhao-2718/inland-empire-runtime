from datetime import datetime, timezone

from .connection import get_db


def list_user_skill_stats(user_id: str) -> dict[str, dict[str, str | int]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            skill_name,
            activated_count,
            resonated_count,
            last_activated_at,
            last_resonated_at
        FROM user_skills
        WHERE user_id = ?
        ORDER BY skill_name ASC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()

    skills: dict[str, dict[str, str | int]] = {}
    for row in rows:
        skills[row["skill_name"]] = {
            "activated_count": int(row["activated_count"] or 0),
            "resonated_count": int(row["resonated_count"] or 0),
        }
        if row["last_activated_at"]:
            skills[row["skill_name"]]["last_activated_at"] = row["last_activated_at"]
        if row["last_resonated_at"]:
            skills[row["skill_name"]]["last_resonated_at"] = row["last_resonated_at"]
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
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()
    cursor.execute(
        """
        INSERT INTO user_skills (
            user_id,
            skill_name,
            activated_count,
            resonated_count,
            last_activated_at,
            last_resonated_at,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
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
    conn.close()


def increment_skill_usage(
    user_id: str, active_skills: list[str] | None, resonated_skill: str | None
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    cursor = conn.cursor()

    for skill_name in sorted(set(active_skills or [])):
        if not skill_name:
            continue
        cursor.execute(
            """
            INSERT INTO user_skills (
                user_id, skill_name, activated_count, last_activated_at, updated_at
            ) VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(user_id, skill_name) DO UPDATE SET
                activated_count = user_skills.activated_count + 1,
                last_activated_at = excluded.last_activated_at,
                updated_at = excluded.updated_at
            """,
            (user_id, skill_name, now, now),
        )

    if resonated_skill:
        cursor.execute(
            """
            INSERT INTO user_skills (
                user_id, skill_name, resonated_count, last_resonated_at, updated_at
            ) VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(user_id, skill_name) DO UPDATE SET
                resonated_count = user_skills.resonated_count + 1,
                last_resonated_at = excluded.last_resonated_at,
                updated_at = excluded.updated_at
            """,
            (user_id, resonated_skill, now, now),
        )

    conn.commit()
    conn.close()
