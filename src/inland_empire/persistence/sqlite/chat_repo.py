import json

from .connection import get_db


def save_message(
    user_id: str,
    role: str,
    content: str,
    internal_monologues: list[dict] = None,
    env_context: dict = None,
) -> int:
    conn = get_db()
    cursor = conn.cursor()
    monologues_json = json.dumps(internal_monologues) if internal_monologues else "[]"
    env_json = json.dumps(env_context) if env_context else "{}"
    cursor.execute(
        "INSERT INTO chat_messages (user_id, role, content, internal_monologues, env_context) VALUES (?, ?, ?, ?, ?)",
        (user_id, role, content, monologues_json, env_json),
    )
    message_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return message_id


def get_chat_history(user_id: str, limit: int = 50, order: str = "ASC") -> list[dict]:
    conn = get_db()
    cursor = conn.cursor()
    # Order by created_at then id: created_at is second-precision, and several
    # messages often share a timestamp (user+assistant pairs written in one
    # turn). Without the id tie-break, ORDER BY created_at DESC LIMIT n can
    # select the WRONG n rows (e.g. the oldest ones) when timestamps tie.
    sql = (
        "SELECT id, role, content, internal_monologues, env_context "
        "FROM chat_messages WHERE user_id = ? "
        f"ORDER BY created_at {order}, id {order} LIMIT ?"
    )
    cursor.execute(sql, (user_id, limit))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "internal_monologues": json.loads(r["internal_monologues"]),
            "env_context": json.loads(r["env_context"] or "{}"),
        }
        for r in rows
    ]


def rollback_messages(user_id: str, message_id: int):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM chat_messages WHERE user_id = ? AND id >= ?", (user_id, message_id)
    )
    conn.commit()
    conn.close()


def clear_chat_history(user_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def get_message_by_id(user_id: str, message_id: int) -> dict | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, role, content, internal_monologues, env_context FROM chat_messages WHERE user_id = ? AND id = ?",
        (user_id, message_id),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row["id"],
        "role": row["role"],
        "content": row["content"],
        "internal_monologues": json.loads(row["internal_monologues"]),
        "env_context": json.loads(row["env_context"] or "{}"),
    }


def get_previous_user_message(user_id: str, before_message_id: int) -> dict | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, role, content, internal_monologues, env_context FROM chat_messages WHERE user_id = ? AND role = 'user' AND id < ? ORDER BY id DESC LIMIT 1",
        (user_id, before_message_id),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row["id"],
        "role": row["role"],
        "content": row["content"],
        "internal_monologues": json.loads(row["internal_monologues"]),
        "env_context": json.loads(row["env_context"] or "{}"),
    }


def update_message_content(
    user_id: str, message_id: int, content: str, internal_monologues: list[dict]
):
    conn = get_db()
    cursor = conn.cursor()
    monologues_json = json.dumps(internal_monologues) if internal_monologues else "[]"
    cursor.execute(
        "UPDATE chat_messages SET content = ?, internal_monologues = ? WHERE user_id = ? AND id = ?",
        (content, monologues_json, user_id, message_id),
    )
    conn.commit()
    conn.close()
