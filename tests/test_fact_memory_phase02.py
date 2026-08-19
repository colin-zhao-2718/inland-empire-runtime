from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from inland_empire.errors import MEMORY_PIPELINE_FAILED
from inland_empire.logic.fact_memory import run_post_persist_memory_pipeline
from inland_empire.persistence import runtime_store as database


def _create_user() -> str:
    return database.create_user(f"fact_entry_{uuid4().hex[:8]}", "hash")


def _make_db_path(prefix: str) -> Path:
    temp_dir = Path(".pytest_tmp_fact_memory")
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir / f"{prefix}_{uuid4().hex}.db"


def _mock_extract_structured_return(payload):
    def _fake_extract_structured(*_args, **_kwargs):
        return payload

    return _fake_extract_structured


def _current_memory_rows(
    user_id: str,
    *,
    memory_class: str,
    topic: str | None = None,
    normalized_value: str | None = None,
) -> list[dict[str, object]]:
    conn = database.get_db()
    cursor = conn.cursor()
    query = (
        "SELECT memory_id, value_text, normalized_value, topic, status "
        "FROM user_memories WHERE user_id = ? AND memory_class = ?"
    )
    params: list[object] = [user_id, memory_class]
    if topic is not None:
        query += " AND topic = ?"
        params.append(topic)
    if normalized_value is not None:
        query += " AND normalized_value = ?"
        params.append(normalized_value)
    query += " ORDER BY created_at ASC"
    cursor.execute(query, params)
    rows = [
        {
            "memory_id": row["memory_id"],
            "value_text": row["value_text"],
            "normalized_value": row["normalized_value"],
            "topic": row["topic"],
            "status": row["status"],
        }
        for row in cursor.fetchall()
    ]
    conn.close()
    return rows


def _evidence_message_ids_for_memory(memory_id: str) -> list[int]:
    conn = database.get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT message_id
        FROM user_memory_evidence
        WHERE memory_id = ?
        ORDER BY message_id ASC
        """,
        (memory_id,),
    )
    rows = [int(row["message_id"]) for row in cursor.fetchall()]
    conn.close()
    return rows


def _count_evidence_rows(memory_id: str) -> int:
    conn = database.get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT COUNT(*) AS evidence_count
        FROM user_memory_evidence
        WHERE memory_id = ?
        """,
        (memory_id,),
    )
    count = int(cursor.fetchone()["evidence_count"])
    conn.close()
    return count


def _checkpoint_state(user_id: str) -> dict[str, object]:
    conn = database.get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            last_summarized_message_id,
            pending_user_turns,
            last_user_message_at,
            last_summary_completed_at,
            last_idle_flush_at
        FROM user_memory_checkpoints
        WHERE user_id = ?
        """,
        (user_id,),
    )
    row = dict(cursor.fetchone() or {})
    conn.close()
    return row


def _location_candidate(message_id: int, value_text: str) -> dict[str, object]:
    return {
        "memory_class": "slot",
        "slot_key": "location",
        "topic": "identity",
        "value_text": value_text,
        "normalized_value": value_text.strip().lower(),
        "source_type": "explicit_user_statement",
        "confidence": 0.92,
        "evidence_message_ids": [message_id],
    }


def _entry_candidate(
    *,
    message_ids: list[int],
    value_text: str,
    detail_text: str,
    source_type: str = "explicit_user_statement",
    confidence: float = 0.92,
) -> dict[str, object]:
    return {
        "memory_class": "entry",
        "slot_key": None,
        "topic": "preference",
        "value_text": value_text,
        "detail_text": detail_text,
        "normalized_value": value_text.strip().lower(),
        "source_type": source_type,
        "confidence": confidence,
        "evidence_message_ids": message_ids,
    }


def test_explicit_preference_statement_creates_current_entry_memory(monkeypatch):
    db_path = _make_db_path("mem_entry_explicit")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    m1 = database.save_message(user_id, "user", "Please be blunt with me.")
    database.save_message(user_id, "assistant", "Understood.")
    m2 = database.save_message(user_id, "user", "I prefer direct feedback.")
    database.save_message(user_id, "assistant", "Understood.")
    m3 = database.save_message(user_id, "user", "Do not cushion it.")
    database.save_message(user_id, "assistant", "Understood.")

    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    {
                        "memory_class": "entry",
                        "slot_key": None,
                        "topic": "preference",
                        "value_text": "Prefers direct feedback",
                        "detail_text": "Dislikes overly soft or padded advice.",
                        "source_type": "explicit_user_statement",
                        "confidence": 0.92,
                        "evidence_message_ids": [m2],
                    }
                ]
            }
        ),
    )

    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m1)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m2)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=m3)

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 1
    assert current_entries[0]["topic"] == "preference"
    assert current_entries[0]["value_text"] == "Prefers direct feedback"
    assert current_entries[0]["detail_text"] == "Dislikes overly soft or padded advice."


def test_idle_flush_persists_explicit_facts_but_skips_inferred_entries_and_marks_idle_flush_at(monkeypatch):
    db_path = _make_db_path("mem_idle_flush")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_user_message_id = database.save_message(
        user_id, "user", "I live in Seattle."
    )
    database.save_message(user_id, "assistant", "Noted.")
    second_user_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback after a few turns."
    )
    database.save_message(user_id, "assistant", "Understood.")

    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    {
                        "memory_class": "slot",
                        "slot_key": "location",
                        "topic": "identity",
                        "value_text": "Seattle",
                        "normalized_value": "seattle",
                        "source_type": "explicit_user_statement",
                        "confidence": 0.92,
                        "evidence_message_ids": [first_user_message_id],
                    },
                    {
                        "memory_class": "entry",
                        "slot_key": None,
                        "topic": "preference",
                        "value_text": "Prefers direct feedback",
                        "detail_text": "This was inferred from repeated turns.",
                        "normalized_value": "prefers direct feedback",
                        "source_type": "high_confidence_multi_turn_inference",
                        "confidence": 0.78,
                        "evidence_message_ids": [
                            first_user_message_id,
                            second_user_message_id,
                        ],
                    },
                ]
            }
        ),
    )

    first_now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    second_now = first_now + timedelta(hours=25)
    now_values = iter([first_now, second_now])

    class _FakeDateTime:
        @staticmethod
        def now(tz=None):
            del tz
            return next(now_values)

        @staticmethod
        def fromisoformat(value):
            return datetime.fromisoformat(value)

    monkeypatch.setattr("inland_empire.logic.fact_memory.datetime", _FakeDateTime)

    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=first_user_message_id)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=second_user_message_id)

    current_slots = database.list_current_slot_memories(user_id)
    current_entries = database.list_current_entry_memories(user_id)
    checkpoint = _checkpoint_state(user_id)

    assert len(current_slots) == 1
    assert current_slots[0]["value_text"] == "Seattle"
    assert current_entries == []
    assert checkpoint["last_idle_flush_at"] is not None


def test_extraction_failure_does_not_advance_checkpoint_or_idle_flush_marker(monkeypatch):
    db_path = _make_db_path("mem_extract_failure")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_user_message_id = database.save_message(user_id, "user", "I live in Seattle.")
    database.save_message(user_id, "assistant", "Noted.")
    second_user_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback."
    )
    database.save_message(user_id, "assistant", "Understood.")

    first_now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    second_now = first_now + timedelta(hours=25)
    third_now = second_now + timedelta(hours=25)
    now_values = iter([first_now, second_now, third_now])

    class _FakeDateTime:
        @staticmethod
        def now(tz=None):
            del tz
            return next(now_values)

        @staticmethod
        def fromisoformat(value):
            return datetime.fromisoformat(value)

    monkeypatch.setattr("inland_empire.logic.fact_memory.datetime", _FakeDateTime)

    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    {
                        "memory_class": "slot",
                        "slot_key": "location",
                        "topic": "identity",
                        "value_text": "Seattle",
                        "normalized_value": "seattle",
                        "source_type": "explicit_user_statement",
                        "confidence": 0.92,
                        "evidence_message_ids": [first_user_message_id],
                    }
                ]
            }
        ),
    )

    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=first_user_message_id)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=second_user_message_id)
    checkpoint_before_failure = _checkpoint_state(user_id)

    third_user_message_id = database.save_message(
        user_id, "user", "I also like concise answers."
    )
    database.save_message(user_id, "assistant", "Understood.")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("structured extraction failed")

    monkeypatch.setattr("inland_empire.logic.fact_memory.extract_structured", _boom)

    # The pipeline reports failure as an orthogonal outcome — it never raises
    # to the turn-persistence caller (errors.MEMORY_PIPELINE_FAILED contract).
    outcome = run_post_persist_memory_pipeline(
        user_id=user_id, user_message_id=third_user_message_id
    )
    assert outcome.ok is False
    assert outcome.error_code == MEMORY_PIPELINE_FAILED

    checkpoint_after_failure = _checkpoint_state(user_id)

    assert checkpoint_after_failure["last_summarized_message_id"] == checkpoint_before_failure[
        "last_summarized_message_id"
    ]
    assert checkpoint_after_failure["last_idle_flush_at"] == checkpoint_before_failure[
        "last_idle_flush_at"
    ]


def test_normal_summarize_stages_inferred_entry_after_repeated_turns(monkeypatch):
    db_path = _make_db_path("mem_entry_inferred")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_user_message_id = database.save_message(
        user_id, "user", "I used to like long explanations."
    )
    database.save_message(user_id, "assistant", "Okay.")
    second_user_message_id = database.save_message(
        user_id, "user", "Now I prefer shorter replies."
    )
    database.save_message(user_id, "assistant", "Okay.")
    third_user_message_id = database.save_message(
        user_id, "user", "These days I want concise answers."
    )
    database.save_message(user_id, "assistant", "Okay.")

    monkeypatch.setattr(
        "inland_empire.logic.fact_memory.extract_structured",
        _mock_extract_structured_return(
            {
                "memories": [
                    {
                        "memory_class": "entry",
                        "slot_key": None,
                        "topic": "preference",
                        "value_text": "Prefers concise answers",
                        "detail_text": "This was inferred across multiple turns.",
                        "normalized_value": "prefers concise answers",
                        "source_type": "high_confidence_multi_turn_inference",
                        "confidence": 0.78,
                        "evidence_message_ids": [
                            first_user_message_id,
                            second_user_message_id,
                            third_user_message_id,
                        ],
                    }
                ]
            }
        ),
    )

    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=first_user_message_id)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=second_user_message_id)
    run_post_persist_memory_pipeline(user_id=user_id, user_message_id=third_user_message_id)

    assert database.list_current_entry_memories(user_id) == []
    pending = database.list_memory_candidates(user_id)
    assert len(pending) == 1
    assert pending[0]["payload"]["value_text"] == "Prefers concise answers"
    assert pending[0]["policy_reason"] == "inference_requires_review"


def test_explicit_statement_upgrades_inferred_current_entry():
    db_path = _make_db_path("mem_entry_upgrade")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    inferred_message_1 = database.save_message(
        user_id, "user", "I used to like long explanations."
    )
    inferred_message_2 = database.save_message(
        user_id, "user", "Now I prefer shorter replies."
    )
    explicit_message_id = database.save_message(
        user_id, "user", "I prefer concise answers."
    )

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            _entry_candidate(
                message_ids=[inferred_message_1, inferred_message_2],
                value_text="Prefers concise answers",
                detail_text="This was inferred from repeated turns.",
                source_type="high_confidence_multi_turn_inference",
                confidence=0.78,
            )
        ],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    first_current_entry = database.list_current_entry_memories(user_id)
    assert len(first_current_entry) == 1
    inferred_memory_id = first_current_entry[0]["memory_id"]

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            _entry_candidate(
                message_ids=[explicit_message_id],
                value_text="Prefers concise answers",
                detail_text="User explicitly said they want concise answers.",
                source_type="explicit_user_statement",
                confidence=0.95,
            )
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 1
    assert current_entries[0]["memory_id"] == inferred_memory_id
    assert current_entries[0]["source_type"] == "explicit_user_statement"
    assert current_entries[0]["detail_text"] == "User explicitly said they want concise answers."
    assert current_entries[0]["confidence"] == 0.95
    assert _evidence_message_ids_for_memory(inferred_memory_id) == [
        inferred_message_1,
        inferred_message_2,
        explicit_message_id,
    ]


def test_inferred_entry_does_not_override_existing_explicit_current_memory():
    db_path = _make_db_path("mem_entry_conflict")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    explicit_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback."
    )
    inferred_message_id = database.save_message(
        user_id, "user", "That preference has stayed true for a while."
    )

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            _entry_candidate(
                message_ids=[explicit_message_id],
                value_text="Prefers direct feedback",
                detail_text="Dislikes overly soft or padded advice.",
                source_type="explicit_user_statement",
            )
        ],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    first_current_entry = database.list_current_entry_memories(user_id)
    assert len(first_current_entry) == 1
    first_memory_id = first_current_entry[0]["memory_id"]

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            _entry_candidate(
                message_ids=[explicit_message_id, inferred_message_id],
                value_text="Prefers direct feedback",
                detail_text="This was inferred from repeated turns.",
                source_type="high_confidence_multi_turn_inference",
                confidence=0.78,
            )
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 1
    assert current_entries[0]["memory_id"] == first_memory_id
    assert current_entries[0]["source_type"] == "explicit_user_statement"
    assert _evidence_message_ids_for_memory(first_memory_id) == [explicit_message_id]


def test_inferred_entry_requires_multiple_distinct_evidence_messages():
    db_path = _make_db_path("mem_entry_inferred_guard")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    message_id = database.save_message(
        user_id, "user", "I prefer concise answers."
    )

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            _entry_candidate(
                message_ids=[message_id, message_id],
                value_text="Prefers concise answers",
                detail_text="This was inferred from repeated turns.",
                source_type="high_confidence_multi_turn_inference",
                confidence=0.78,
            )
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    assert database.list_current_entry_memories(user_id) == []


def test_entry_reaffirmation_updates_existing_row_instead_of_duplicating():
    db_path = _make_db_path("mem_entry_reaffirm")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_message_id = database.save_message(user_id, "user", "I prefer direct feedback.")
    second_message_id = database.save_message(user_id, "user", "Still true: be direct with me.")
    current_now = datetime.now(timezone.utc)

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "preference",
                "value_text": "Prefers direct feedback",
                "detail_text": "Dislikes overly soft or padded advice.",
                "normalized_value": "prefers direct feedback",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [first_message_id],
            }
        ],
        now=current_now - timedelta(days=7),
        mode="normal_summarize",
    )
    first_current_entry = database.list_current_entry_memories(user_id)
    assert len(first_current_entry) == 1
    first_memory_id = first_current_entry[0]["memory_id"]

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "preference",
                "value_text": "Prefers direct feedback",
                "detail_text": "Dislikes overly soft or padded advice.",
                "normalized_value": "prefers direct feedback",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [second_message_id],
            }
        ],
        now=current_now,
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)
    all_entry_rows = _current_memory_rows(
        user_id,
        memory_class="entry",
        topic="preference",
        normalized_value="prefers direct feedback",
    )

    assert len(current_entries) == 1
    assert current_entries[0]["memory_id"] == first_memory_id
    assert len(all_entry_rows) == 1
    assert _evidence_message_ids_for_memory(first_memory_id) == [
        first_message_id,
        second_message_id,
    ]


def test_distinct_entry_values_can_coexist_under_same_topic():
    db_path = _make_db_path("mem_entry_coexist")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback."
    )
    second_message_id = database.save_message(
        user_id, "user", "I also like concise answers."
    )

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "preference",
                "value_text": "Prefers direct feedback",
                "detail_text": "Dislikes overly soft or padded advice.",
                "normalized_value": "prefers direct feedback",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [first_message_id],
            }
        ],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "preference",
                "value_text": "Likes concise answers",
                "detail_text": "Does not want long-winded replies.",
                "normalized_value": "likes concise answers",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [second_message_id],
            }
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 2
    assert {entry["value_text"] for entry in current_entries} == {
        "Prefers direct feedback",
        "Likes concise answers",
    }


def test_same_entry_candidate_remerge_does_not_duplicate_evidence():
    db_path = _make_db_path("mem_entry_evidence_dedupe")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    message_id = database.save_message(user_id, "user", "I prefer direct feedback.")
    candidate = {
        "memory_class": "entry",
        "slot_key": None,
        "topic": "preference",
        "value_text": "Prefers direct feedback",
        "detail_text": "Dislikes overly soft or padded advice.",
        "normalized_value": "prefers direct feedback",
        "source_type": "explicit_user_statement",
        "confidence": 0.92,
        "evidence_message_ids": [message_id],
    }

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[candidate],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[candidate],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 1
    assert _evidence_message_ids_for_memory(current_entries[0]["memory_id"]) == [
        message_id
    ]
    assert _count_evidence_rows(current_entries[0]["memory_id"]) == 1


def test_same_normalized_entry_text_can_exist_under_different_topics():
    db_path = _make_db_path("mem_entry_topic_scope")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    preference_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback."
    )
    life_context_message_id = database.save_message(
        user_id, "user", "I prefer direct feedback."
    )

    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "preference",
                "value_text": "Prefers direct feedback",
                "detail_text": "Dislikes overly soft or padded advice.",
                "normalized_value": "prefers direct feedback",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [preference_message_id],
            }
        ],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    database.merge_user_memory_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "entry",
                "slot_key": None,
                "topic": "life_context",
                "value_text": "Prefers direct feedback",
                "detail_text": "Direct communication is part of how they like information.",
                "normalized_value": "prefers direct feedback",
                "source_type": "explicit_user_statement",
                "confidence": 0.92,
                "evidence_message_ids": [life_context_message_id],
            }
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_entries = database.list_current_entry_memories(user_id)

    assert len(current_entries) == 2
    assert {entry["topic"] for entry in current_entries} == {"preference", "life_context"}


def test_slot_reaffirmation_preserves_existing_payload_and_evidence():
    db_path = _make_db_path("mem_slot_reaffirm")
    database.set_db_path(str(db_path))
    database.init_db()
    user_id = _create_user()

    first_message_id = database.save_message(user_id, "user", "I live in Hangzhou.")
    second_message_id = database.save_message(
        user_id, "user", "I live in Hangzhou, China."
    )

    database.merge_user_memory_slot_candidates(
        user_id=user_id,
        candidates=[_location_candidate(first_message_id, "Hangzhou")],
        now=datetime.now(timezone.utc) - timedelta(days=1),
        mode="normal_summarize",
    )
    first_current_slot = database.list_current_slot_memories(user_id)
    assert len(first_current_slot) == 1
    first_memory_id = first_current_slot[0]["memory_id"]

    database.merge_user_memory_slot_candidates(
        user_id=user_id,
        candidates=[
            {
                "memory_class": "slot",
                "slot_key": "location",
                "topic": "identity",
                "value_text": "Hangzhou, China",
                "normalized_value": "hangzhou",
                "source_type": "explicit_user_statement",
                "confidence": 0.95,
                "evidence_message_ids": [second_message_id],
            }
        ],
        now=datetime.now(timezone.utc),
        mode="normal_summarize",
    )

    current_slots = database.list_current_slot_memories(user_id)

    assert len(current_slots) == 1
    assert current_slots[0]["memory_id"] == first_memory_id
    assert current_slots[0]["value_text"] == "Hangzhou"
    assert current_slots[0]["normalized_value"] == "hangzhou"
    assert _evidence_message_ids_for_memory(first_memory_id) == [
        first_message_id,
        second_message_id,
    ]
