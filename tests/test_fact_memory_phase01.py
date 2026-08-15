from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from inland_empire.logic.fact_memory import (
    extract_explicit_slot_memory_candidates,
    run_post_persist_memory_pipeline,
)
from inland_empire.persistence import runtime_store as database


def _create_user() -> str:
    return database.create_user("fact_user", "hash")


def _make_db_path(prefix: str) -> Path:
    temp_dir = Path(".pytest_tmp_fact_memory")
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir / f"{prefix}_{uuid4().hex}.db"


def _mock_extract_structured_return(payload):
    def _fake_extract_structured(*_args, **_kwargs):
        return payload

    return _fake_extract_structured


def _location_candidate(message_id: int, value_text: str) -> dict[str, object]:
    return {
        "slot_key": "location",
        "value_text": value_text,
        "normalized_value": value_text.strip().lower(),
        "source_type": "explicit_user_statement",
        "confidence": 0.92,
        "evidence_message_ids": [message_id],
    }


def test_extract_explicit_slot_candidates_ignores_relationship_status(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    {
                        "slot_key": "relationship_status",
                        "value_text": "married",
                        "normalized_value": "married",
                        "source_type": "explicit_user_statement",
                        "confidence": 0.92,
                        "evidence_message_ids": [1],
                    },
                    {
                        "slot_key": "location",
                        "value_text": "Hangzhou",
                        "normalized_value": "hangzhou",
                        "source_type": "explicit_user_statement",
                        "confidence": 0.92,
                        "evidence_message_ids": [2],
                    },
                ]
            }
        ),
    )

    candidates = extract_explicit_slot_memory_candidates(
        [
            {"id": 1, "content": "I am married."},
            {"id": 2, "content": "I live in Hangzhou."},
        ]
    )

    assert len(candidates) == 1
    assert candidates[0]["slot_key"] == "location"
    assert candidates[0]["normalized_value"] == "hangzhou"


def test_extract_explicit_slot_candidates_returns_empty_on_llm_failure(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("llm unavailable")

    monkeypatch.setattr("inland_empire.logic.fact_memory.extract_structured", _boom)

    candidates = extract_explicit_slot_memory_candidates(
        [{"id": 1, "content": "I live in Hangzhou."}]
    )

    assert candidates == []


def test_first_checkpoint_does_not_backfill_older_user_history():
    db_path = _make_db_path("mem_checkpoint")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    historical_message_id = database.save_message(user_id, "user", "I live in Shanghai.")
    database.save_message(user_id, "assistant", "Noted.")
    new_message_id = database.save_message(user_id, "user", "I live in Hangzhou.")

    checkpoint = database.upsert_memory_checkpoint_for_user_turn(
        user_id=user_id,
        user_message_id=new_message_id,
        now=datetime.now(timezone.utc),
    )

    assert checkpoint["last_summarized_message_id"] == historical_message_id
    assert checkpoint["pending_user_turns"] == 1


def test_fact_memory_conflict_in_single_window_preserves_history(monkeypatch):
    db_path = _make_db_path("mem_conflict")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    m1 = database.save_message(user_id, "user", "I live in Shanghai.")
    database.save_message(user_id, "assistant", "ok")
    m2 = database.save_message(user_id, "user", "Actually I live in Hangzhou now.")
    database.save_message(user_id, "assistant", "ok")
    m3 = database.save_message(user_id, "user", "Yes, Hangzhou.")
    database.save_message(user_id, "assistant", "ok")

    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    _location_candidate(m2, "Hangzhou"),
                    _location_candidate(m1, "Shanghai"),
                ]
            }
        ),
    )

    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m1)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m2)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m3)

    location_memories = [
        memory
        for memory in database.list_slot_memories(user_id)
        if memory["slot_key"] == "location"
    ]
    assert [memory["status"] for memory in location_memories] == [
        "current",
        "superseded",
    ]
    assert [memory["normalized_value"] for memory in location_memories] == [
        "hangzhou",
        "shanghai",
    ]


def test_reaffirming_old_memory_resets_freshness_to_fresh():
    db_path = _make_db_path("mem_freshness")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    old_now = datetime.now(timezone.utc) - timedelta(days=120)
    current_now = datetime.now(timezone.utc)
    old_message_id = database.save_message(user_id, "user", "I live in Seattle.")
    current_message_id = database.save_message(user_id, "user", "I still live in Seattle.")

    database.merge_user_memory_slot_candidates(
        user_id=user_id,
        candidates=[_location_candidate(old_message_id, "Seattle")],
        now=old_now,
        mode="normal_summarize",
    )
    database.merge_user_memory_slot_candidates(
        user_id=user_id,
        candidates=[_location_candidate(current_message_id, "Seattle")],
        now=current_now,
        mode="normal_summarize",
    )

    current_location = [
        memory
        for memory in database.list_current_slot_memories(user_id)
        if memory["slot_key"] == "location" and memory["status"] == "current"
    ]
    assert len(current_location) == 1
    assert current_location[0]["freshness_state"] == "fresh"
