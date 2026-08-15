from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import pytest

from inland_empire.persistence import runtime_store as database


def _load_context_module():
    return import_module("inland_empire.logic.user_memory_context")


def _make_db_path(prefix: str) -> Path:
    temp_dir = Path(".pytest_tmp_user_memory_context")
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir / f"{prefix}_{uuid4().hex}.db"


def _create_user(prefix: str) -> str:
    return database.create_user(f"{prefix}_{uuid4().hex[:8]}", "hash")


def _insert_memory_row(
    *,
    user_id: str,
    memory_id: str,
    memory_class: str,
    slot_key: str | None,
    topic: str,
    value_text: str,
    detail_text: str,
    normalized_value: str,
    source_type: str,
    confidence: float,
    freshness_state: str,
    status: str,
    timestamp: str,
) -> None:
    conn = database.get_db()
    cursor = conn.cursor()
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
            valid_to,
            superseded_at,
            superseded_by_memory_id,
            last_used_at,
            created_at,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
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
            timestamp,
            timestamp,
            timestamp,
            timestamp,
            None,
            None,
            None,
            None,
            timestamp,
            timestamp,
        ),
    )
    conn.commit()
    conn.close()


def test_build_user_memory_context_renders_confidence_and_freshness_notes(monkeypatch):
    context_module = _load_context_module()
    now = datetime(2026, 4, 6, tzinfo=timezone.utc)

    monkeypatch.setattr(
        context_module.database,
        "list_current_slot_memories",
        lambda _user_id: [
            {
                "memory_id": "mem_slot_1",
                "slot_key": "occupation",
                "value_text": "teacher",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "freshness_state": "aging",
                "last_reaffirmed_at": "2026-02-19T00:00:00+00:00",
                "status": "current",
            }
        ],
    )
    monkeypatch.setattr(
        context_module.database,
        "list_current_entry_memories",
        lambda _user_id: [
            {
                "memory_id": "mem_entry_1",
                "topic": "preference",
                "value_text": "Prefers direct feedback",
                "detail_text": "Dislikes overly soft or padded advice.",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "freshness_state": "fresh",
                "last_reaffirmed_at": "2026-04-05T00:00:00+00:00",
                "status": "current",
            }
        ],
    )

    context = context_module.build_user_memory_context("user_1", now=now, mode="chat")

    assert "profile_slots" in context
    assert "memory_entries" in context
    assert context["profile_slots"][0]["effective_confidence"] == pytest.approx(0.782)
    assert "46 days ago" in context["profile_slots"][0]["note"]
    assert "reaffirmed recently" not in context["profile_slots"][0]["note"]
    assert context["memory_entries"][0]["summary"] == "Prefers direct feedback"
    assert (
        context["memory_entries"][0]["note"]
        == "Explicitly stated by the user and reaffirmed recently."
    )


def test_build_user_memory_context_ignores_non_current_rows(monkeypatch):
    context_module = _load_context_module()

    monkeypatch.setattr(
        context_module.database,
        "list_current_slot_memories",
        lambda _user_id: [
            {
                "memory_id": "mem_old",
                "slot_key": "location",
                "value_text": "Shanghai",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "freshness_state": "stale",
                "last_reaffirmed_at": "2025-12-01T00:00:00+00:00",
                "status": "superseded",
            },
            {
                "memory_id": "mem_new",
                "slot_key": "location",
                "value_text": "Hangzhou",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "freshness_state": "fresh",
                "last_reaffirmed_at": "2026-04-05T00:00:00+00:00",
                "status": "current",
            },
        ],
    )
    monkeypatch.setattr(
        context_module.database,
        "list_current_entry_memories",
        lambda _user_id: [],
    )

    context = context_module.build_user_memory_context(
        "user_1",
        now=datetime.now(timezone.utc),
        mode="chat",
    )

    assert [item["value"] for item in context["profile_slots"]] == ["Hangzhou"]


def test_build_user_memory_context_recomputes_freshness_from_last_reaffirmed(monkeypatch):
    context_module = _load_context_module()
    now = datetime(2026, 4, 6, tzinfo=timezone.utc)

    monkeypatch.setattr(
        context_module.database,
        "list_current_slot_memories",
        lambda _user_id: [
            {
                "memory_id": "mem_slot_old",
                "slot_key": "location",
                "value_text": "Seattle",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "freshness_state": "fresh",
                "last_reaffirmed_at": "2025-12-01T00:00:00+00:00",
                "status": "current",
            }
        ],
    )
    monkeypatch.setattr(
        context_module.database,
        "list_current_entry_memories",
        lambda _user_id: [],
    )

    context = context_module.build_user_memory_context("user_1", now=now, mode="chat")

    assert context["profile_slots"][0]["freshness_state"] == "stale"
    assert context["profile_slots"][0]["effective_confidence"] == pytest.approx(0.598)
    assert "126 days ago" in context["profile_slots"][0]["note"]
    assert "reaffirmed recently" not in context["profile_slots"][0]["note"]


def test_list_current_slot_memories_returns_current_rows_through_facade():
    db_path = _make_db_path("slot_current")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user("slot-current")
    timestamp = "2026-04-06T00:00:00+00:00"

    _insert_memory_row(
        user_id=user_id,
        memory_id="mem_slot_old",
        memory_class="slot",
        slot_key="location",
        topic="identity",
        value_text="Shanghai",
        detail_text="",
        normalized_value="shanghai",
        source_type="explicit_user_statement",
        confidence=0.92,
        freshness_state="stale",
        status="superseded",
        timestamp=timestamp,
    )
    _insert_memory_row(
        user_id=user_id,
        memory_id="mem_slot_new",
        memory_class="slot",
        slot_key="location",
        topic="identity",
        value_text="Hangzhou",
        detail_text="",
        normalized_value="hangzhou",
        source_type="explicit_user_statement",
        confidence=0.92,
        freshness_state="fresh",
        status="current",
        timestamp=timestamp,
    )

    memories = database.list_current_slot_memories(user_id)

    assert [memory["status"] for memory in memories] == ["current"]
    assert [memory["value_text"] for memory in memories] == ["Hangzhou"]


def test_list_current_entry_memories_returns_current_rows_through_facade():
    db_path = _make_db_path("entry_current")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user("entry-current")
    timestamp = "2026-04-06T00:00:00+00:00"

    _insert_memory_row(
        user_id=user_id,
        memory_id="mem_entry_1",
        memory_class="entry",
        slot_key=None,
        topic="preference",
        value_text="Prefers direct feedback",
        detail_text="Dislikes overly soft or padded advice.",
        normalized_value="prefers direct feedback",
        source_type="explicit_user_statement",
        confidence=0.92,
        freshness_state="fresh",
        status="current",
        timestamp=timestamp,
    )

    memories = database.list_current_entry_memories(user_id)

    assert memories[0]["topic"] == "preference"
    assert memories[0]["value_text"] == "Prefers direct feedback"


def test_list_slot_memories_returns_history_rows_through_facade():
    db_path = _make_db_path("slot_history")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user("slot-history")
    old_timestamp = "2026-03-01T00:00:00+00:00"
    new_timestamp = "2026-04-06T00:00:00+00:00"

    _insert_memory_row(
        user_id=user_id,
        memory_id="mem_slot_old",
        memory_class="slot",
        slot_key="location",
        topic="identity",
        value_text="Shanghai",
        detail_text="",
        normalized_value="shanghai",
        source_type="explicit_user_statement",
        confidence=0.92,
        freshness_state="stale",
        status="superseded",
        timestamp=old_timestamp,
    )
    _insert_memory_row(
        user_id=user_id,
        memory_id="mem_slot_new",
        memory_class="slot",
        slot_key="location",
        topic="identity",
        value_text="Hangzhou",
        detail_text="",
        normalized_value="hangzhou",
        source_type="explicit_user_statement",
        confidence=0.92,
        freshness_state="fresh",
        status="current",
        timestamp=new_timestamp,
    )

    memories = database.list_slot_memories(user_id)

    assert [memory["status"] for memory in memories] == ["current", "superseded"]
    assert [memory["value_text"] for memory in memories] == ["Hangzhou", "Shanghai"]
