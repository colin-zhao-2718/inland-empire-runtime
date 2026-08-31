"""Demo persona seed + offline reference experience tests (docs §3, §7.6)."""

from datetime import datetime, timezone

import pytest

from inland_empire.logic.user_memory_context import build_user_memory_context
from inland_empire.persistence import runtime_store as database
from inland_empire.persistence.sqlite.connection import get_db


@pytest.fixture
def demo_db(tmp_path, monkeypatch):
    db_path = tmp_path / "demo.db"
    monkeypatch.setattr(
        "inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path)
    )
    database.init_db()
    return db_path


def test_ensure_demo_persona_is_idempotent_and_seeded(demo_db):
    from inland_empire.demo.demo_persona import ensure_demo_persona

    uid1 = ensure_demo_persona()
    uid2 = ensure_demo_persona()
    assert uid1 == uid2

    profile = database.get_user_profile(uid1)
    assert profile is not None
    thoughts = {thought.name: thought for thought in profile.thoughts}
    assert thoughts["潮汐来信"].state.value == "discovered"
    assert thoughts["潮汐来信"].english_name == "Letters from the Tide"
    assert thoughts["潮汐来信"].progress == 0
    assert thoughts["灯塔守望"].state.value == "researching"
    assert thoughts["灯塔守望"].progress == 8
    assert thoughts["灯塔守望"].required_progress == 10
    assert thoughts["灯塔守望"].english_name == "Lighthouse Vigil"
    assert thoughts["门后的声音"].state.value == "internalized"
    assert thoughts["门后的声音"].progress == 10

    stats = database.list_user_skill_stats(uid1)
    assert stats["Inland Empire"]["activated_count"] == 14
    assert stats["Volition"]["resonated_count"] == 3

    history = database.get_chat_history(uid1, limit=10, order="ASC")
    assert [row["role"] for row in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    with get_db() as conn:
        memory_count = conn.execute(
            "SELECT COUNT(*) AS n FROM user_memories WHERE user_id = ?", (uid1,)
        ).fetchone()["n"]
    assert memory_count == 3

    context = build_user_memory_context(
        uid1, now=datetime.now(timezone.utc), mode="chat"
    )
    assert len(context["profile_slots"]) >= 2
    assert len(context["memory_entries"]) >= 1


def test_reference_demo_runs_offline_and_evolves_persona(demo_db):
    from inland_empire.demo.reference_demo import run_reference_demo

    assert run_reference_demo() == 0

    user_row = database.get_user_by_username("demo")
    assert user_row is not None
    user_id = user_row["id"]
    profile = database.get_user_profile(user_id)
    assert profile is not None
    lighthouse = next(t for t in profile.thoughts if t.name == "灯塔守望")
    assert lighthouse.state.value == "internalized"
    assert lighthouse.progress == 10

    assert database.list_pending_internalization_events(user_id) == []

    stats = database.list_user_skill_stats(user_id)
    assert stats["Inland Empire"]["activated_count"] >= 14


def test_reference_demo_is_deterministic_across_reruns(demo_db):
    from inland_empire.demo.reference_demo import run_reference_demo

    for _ in range(2):
        assert run_reference_demo() == 0
        user_id = database.get_user_by_username("demo")["id"]
        profile = database.get_user_profile(user_id)
        lighthouse = next(t for t in profile.thoughts if t.name == "灯塔守望")
        assert lighthouse.state.value == "internalized"
        assert lighthouse.progress == 10
        assert database.list_pending_internalization_events(user_id) == []
        # reset wipes tour messages; each run leaves exactly seed(4) + 3 turns(6)
        assert len(database.get_chat_history(user_id, limit=100, order="ASC")) == 10


@pytest.mark.parametrize("engine", ["langgraph", "plain"])
def test_reference_demo_never_calls_provider_even_in_dynamic_mode(
    demo_db, monkeypatch, engine
):
    from unittest.mock import patch

    from inland_empire.demo.reference_demo import run_reference_demo

    monkeypatch.setenv("LLM_DYNAMIC_RESPONSE_MODE", "1")
    monkeypatch.setenv("COGNITIVE_PIPELINE_ENGINE", engine)

    def _guard(*_args, **_kwargs):
        raise AssertionError("provider call reached in offline demo")

    with (
        patch(
            "inland_empire.logic.response_mode.extract_structured",
            side_effect=_guard,
        ),
        patch(
            "inland_empire.llm.structured.agenerate_structured",
            side_effect=_guard,
        ),
        patch(
            "inland_empire.llm.transport.agenerate_response",
            side_effect=_guard,
        ),
    ):
        assert run_reference_demo() == 0


def test_reference_demo_refuses_unowned_demo_username(demo_db):
    from inland_empire.demo.reference_demo import run_reference_demo

    user_id = database.create_user("demo", "hash")
    database.save_message(user_id, "user", "precious data", env_context={})

    rc = run_reference_demo()
    assert rc == 1

    history = database.get_chat_history(user_id, limit=10, order="ASC")
    assert [row["content"] for row in history] == ["precious data"]
    profile = database.get_user_profile(user_id)
    assert profile is not None
    assert profile.thoughts == []


def test_cli_demo_propagates_ownership_failure(demo_db, monkeypatch):
    from inland_empire.cli import main

    user_id = database.create_user("demo", "hash")
    database.save_message(user_id, "user", "precious data", env_context={})
    monkeypatch.setattr("sys.argv", ["ie", "demo"])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    history = database.get_chat_history(user_id, limit=10, order="ASC")
    assert [row["content"] for row in history] == ["precious data"]
