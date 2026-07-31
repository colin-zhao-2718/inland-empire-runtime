import sqlite3
from uuid import uuid4

from .connection import get_db


def create_user(username: str, password_hash: str) -> str:
    conn = get_db()
    cursor = conn.cursor()
    user_id = str(uuid4())
    try:
        cursor.execute(
            "INSERT INTO users (id, username, password_hash) VALUES (?, ?, ?)",
            (user_id, username, password_hash),
        )
        cursor.execute("INSERT INTO user_profiles (user_id) VALUES (?)", (user_id,))
        conn.commit()
        return user_id
    except sqlite3.IntegrityError as err:
        conn.rollback()
        raise ValueError("Username already exists") from err
    finally:
        conn.close()


def get_user_by_username(username: str) -> sqlite3.Row | None:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    return row


def update_last_login(user_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE users SET last_login_at = CURRENT_TIMESTAMP WHERE id = ?", (user_id,)
    )
    conn.commit()
    conn.close()
