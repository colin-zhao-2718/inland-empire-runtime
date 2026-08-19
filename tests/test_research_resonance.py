"""Research resonance tracer bullet tests.

Covers docs/product_direction.md §7.1: deterministic trigger matching, fixed
+1 progress, atomic progress + internalization + pending-event transition,
save-gated application, ephemeral no-op, pending-event acknowledgment, session
cache invalidation, and the integration chain
AgentRuntime -> AgentSession -> EffectApplier -> reload session.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inland_empire.core.nodes.research_resonance import research_resonance_node
from inland_empire.core.psyche_model import ThoughtState
from inland_empire.logic.research_resonance import (
    match_research_resonance,
    resonance_hit_count,
)
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.agent_runtime import AgentRuntime
from tests.path_helpers import build_runtime_test_paths

MATCH_MESSAGE = "灯塔在夜航中亮起，海雾散开了"
MATCH_TRIGGERS = ["灯塔", "夜航", "海雾"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_path = build_runtime_test_paths(
        tmp_path, db_name="test_resonance.db"
    ).runtime_db
    monkeypatch.setattr(
        "inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path)
    )
    database.init_db()
    return database


@pytest.fixture
def mock_memory_store():
    store = MagicMock()
    store.query_user_thought_triggers.return_value = None
    store.sync_user_thought_triggers.return_value = None
    return store


def _seed_thought(
    db,
    *,
    user_id: str,
    thought_definition_id: str,
    name: str,
    progress: int,
    required_progress: int,
    triggers: list[str],
) -> str:
    db.upsert_thought_definition(
        thought_definition_id=thought_definition_id,
        source_type="game_seeded",
        creator_user_id=None,
        name=name,
        english_name=f"EN {name}",
        problem=f"{name} problem",
        resolution=f"{name} resolution",
        research_modifiers={},
        resolution_modifiers={},
        event_buffs={},
        narrative_override=None,
        required_progress=required_progress,
        trigger_semantics=triggers,
        semantic_text_version="v_test",
        image_prompt="",
        image_url=None,
    )
    return db.create_user_thought(
        user_id=user_id,
        thought_definition_id=thought_definition_id,
        state="researching",
        progress=progress,
    )


@pytest.fixture
def seeded_user(isolated_db):
    user_id = isolated_db.create_user("persona_resonance", "hash")
    _seed_thought(
        isolated_db,
        user_id=user_id,
        thought_definition_id="tdf_lighthouse",
        name="灯塔守望",
        progress=4,
        required_progress=5,
        triggers=MATCH_TRIGGERS,
    )
    return user_id


# ---------------------------------------------------------------------------
# Deterministic matcher (pure)
# ---------------------------------------------------------------------------


class TestMatcher:
    def test_hit_counts_distinct_triggers(self):
        payload = {"trigger_semantics": MATCH_TRIGGERS}
        assert resonance_hit_count(MATCH_MESSAGE, payload) == 3

    def test_best_match_wins(self):
        weaker = {"user_thought_id": "a", "trigger_semantics": ["灯塔"]}
        stronger = {"user_thought_id": "b", "trigger_semantics": MATCH_TRIGGERS}
        result = match_research_resonance(MATCH_MESSAGE, [weaker, stronger])
        assert result["user_thought_id"] == "b"

    def test_no_hit_returns_none(self):
        payload = {"user_thought_id": "a", "trigger_semantics": ["海鸥", "风暴"]}
        assert match_research_resonance(MATCH_MESSAGE, [payload]) is None

    def test_tie_resolves_to_first_in_order(self):
        first = {"user_thought_id": "a", "trigger_semantics": ["灯塔"]}
        second = {"user_thought_id": "b", "trigger_semantics": ["灯塔"]}
        result = match_research_resonance(MATCH_MESSAGE, [first, second])
        assert result["user_thought_id"] == "a"

    def test_empty_triggers_never_match(self):
        payload = {"user_thought_id": "a", "trigger_semantics": []}
        assert match_research_resonance(MATCH_MESSAGE, [payload]) is None

    def test_case_insensitive_english(self):
        payload = {"trigger_semantics": ["LIGHTHOUSE"]}
        assert resonance_hit_count("the lighthouse is lit", payload) == 1


# ---------------------------------------------------------------------------
# Node (runtime truth -> match -> effect)
# ---------------------------------------------------------------------------


class TestNode:
    def test_emits_advance_effect_for_match(self):
        payload = {
            "user_thought_id": "uth_1",
            "thought_definition_id": "tdf_1",
            "name": "灯塔守望",
            "progress": 4,
            "required_progress": 5,
            "trigger_semantics": MATCH_TRIGGERS,
        }
        with (
            patch(
                "inland_empire.persistence.runtime_store.list_researching_user_thought_ids",
                return_value=["uth_1"],
            ),
            patch(
                "inland_empire.persistence.runtime_store.get_runtime_thought_payload",
                return_value=payload,
            ),
        ):
            result = research_resonance_node(
                {"user_id": "u1", "message": MATCH_MESSAGE, "turn_id": "turn_1"}
            )
        effects = result["effect_intents"]
        assert len(effects) == 1
        assert effects[0].kind == "advance_thought_research"
        assert effects[0].payload["user_thought_id"] == "uth_1"
        assert result["thought_research_resonance_event"]["name"] == "灯塔守望"

    def test_no_match_no_effect(self):
        with (
            patch(
                "inland_empire.persistence.runtime_store.list_researching_user_thought_ids",
                return_value=["uth_1"],
            ),
            patch(
                "inland_empire.persistence.runtime_store.get_runtime_thought_payload",
                return_value={
                    "user_thought_id": "uth_1",
                    "trigger_semantics": ["海鸥"],
                },
            ),
        ):
            result = research_resonance_node(
                {"user_id": "u1", "message": MATCH_MESSAGE, "turn_id": "turn_1"}
            )
        assert result.get("effect_intents") is None

    def test_strict_factual_turn_skips(self):
        result = research_resonance_node(
            {
                "user_id": "u1",
                "message": MATCH_MESSAGE,
                "turn_id": "turn_1",
                "needs_background": True,
                "factuality_mode": "strict",
            }
        )
        assert result == {}


# ---------------------------------------------------------------------------
# Storage: atomic transition
# ---------------------------------------------------------------------------


class TestAtomicTransition:
    def test_advance_below_threshold_stays_researching(self, isolated_db, seeded_user):
        result = isolated_db.advance_thought_research(
            seeded_user, "uth_placeholder_missing"
        )
        assert result is None  # unknown id -> no-op, not an error

        # a fresh thought at 2/10: one advance stays researching
        uth = _seed_thought(
            isolated_db,
            user_id=seeded_user,
            thought_definition_id="tdf_mid",
            name="中途思维",
            progress=2,
            required_progress=10,
            triggers=["礁石"],
        )
        result = isolated_db.advance_thought_research(seeded_user, uth)
        assert result is not None
        assert result["internalized"] is False
        assert result["progress"] == 3
        assert result["event_id"] is None
        assert isolated_db.list_pending_internalization_events(seeded_user) == []

    def test_threshold_internalizes_and_creates_event_atomically(
        self, isolated_db, seeded_user
    ):
        uth = isolated_db.list_researching_user_thought_ids(seeded_user)[0]
        result = isolated_db.advance_thought_research(seeded_user, uth)
        # progress 4 -> 5 == required -> internalized
        assert result["internalized"] is True
        assert result["state"] == "internalized"
        assert result["event_id"] is not None

        payload = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        assert payload["state"] == "internalized"
        assert payload["is_activatable"] is True
        assert payload["progress"] == 5

        pending = isolated_db.list_pending_internalization_events(seeded_user)
        assert len(pending) == 1
        assert pending[0]["user_thought_id"] == uth
        assert pending[0]["thought_name"] == "灯塔守望"

        # the thought is no longer researching
        assert uth not in isolated_db.list_researching_user_thought_ids(seeded_user)

    def test_snapshot_never_overwrites_progress(self, isolated_db, seeded_user):
        uth = isolated_db.list_researching_user_thought_ids(seeded_user)[0]
        isolated_db.advance_thought_research(seeded_user, uth)  # 4 -> 5, internalized
        # A stale snapshot re-sync must not move progress/state back.
        payload = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        payload["state"] = "researching"
        payload["progress"] = 0
        isolated_db.update_user_thoughts(seeded_user, [payload])
        fresh = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        assert fresh["state"] == "internalized"
        assert fresh["progress"] == 5


# ---------------------------------------------------------------------------
# Integration: AgentRuntime -> AgentSession -> EffectApplier -> reload
# ---------------------------------------------------------------------------


@pytest.fixture
def silent_graph_nodes():
    """Replace LLM-calling graph nodes with inert stubs so the engine turn is
    deterministic and provider-free (research_resonance stays real)."""
    async def _noop_background(state):
        return {
            "background_context": {
                "summary": "",
                "risk_level": "none",
                "factual_claims": [],
                "uncertainties": [],
                "sources": [],
            }
        }

    async def _noop_routing(state, *, user_psyche=None):
        return {"active_skills": [], "anchor_skills": [], "chorus_skills": []}

    async def _noop_execute(state, *, user_psyche=None):
        return {"internal_monologues": [], "skill_outputs": []}

    async def _noop_synthesis(state, *, user_psyche=None):
        return {"response": "ok"}

    patches = [
        patch(
            "inland_empire.core.graph.safety_check_node",
            MagicMock(return_value={}),
        ),
        patch(
            "inland_empire.core.graph.background_fetch_node",
            AsyncMock(side_effect=_noop_background),
        ),
        patch(
            "inland_empire.core.graph.intent_resonance_node",
            AsyncMock(return_value={}),
        ),
        patch(
            "inland_empire.core.graph.route_skills_node",
            AsyncMock(side_effect=_noop_routing),
        ),
        patch(
            "inland_empire.core.graph.execute_skills_node",
            AsyncMock(side_effect=_noop_execute),
        ),
        patch(
            "inland_empire.core.graph.synthesis_node",
            AsyncMock(side_effect=_noop_synthesis),
        ),
    ]
    for p in patches:
        p.start()
    yield
    for p in patches:
        p.stop()


def _make_runtime(mock_memory_store):
    with patch(
        "inland_empire.managers.agent_manager.create_memory_store",
        return_value=mock_memory_store,
    ):
        from inland_empire.managers.agent_manager import AgentManager

        manager = AgentManager()
    return AgentRuntime(agent_manager=manager)


@pytest.mark.asyncio
async def test_save_advances_progress_and_internalizes(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)

    result = await runtime.observe(
        seeded_user, MATCH_MESSAGE, save_policy="save"
    )

    assert result.response == "ok"
    assert result.internalization_events == []  # nothing pending at turn start

    uth = isolated_db.list_researching_user_thought_ids(seeded_user)
    assert uth == []  # the only researching thought internalized

    pending = isolated_db.list_pending_internalization_events(seeded_user)
    assert len(pending) == 1
    payload = isolated_db.get_runtime_thought_payload(
        pending[0]["user_thought_id"], seeded_user
    )
    assert payload["state"] == "internalized"
    assert payload["is_activatable"] is True
    assert payload["progress"] == 5

    # session cache invalidated: next access re-hydrates from storage
    session = runtime.agent_manager.get_session(seeded_user)
    assert session.user_psyche.thoughts[0].state == ThoughtState.INTERNALIZED
    assert session.user_psyche.thoughts[0].progress == 5


@pytest.mark.asyncio
async def test_next_persisted_turn_surfaces_then_acknowledges_event(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)

    # Turn 1: save -> internalizes, event pending, not yet surfaced/acked
    await runtime.observe(seeded_user, MATCH_MESSAGE, save_policy="save")
    assert len(isolated_db.list_pending_internalization_events(seeded_user)) == 1

    # Turn 2: save -> event hydrated at turn start, surfaced, then acked
    result = await runtime.observe(seeded_user, MATCH_MESSAGE, save_policy="save")
    assert len(result.internalization_events) == 1
    assert result.internalization_events[0]["thought_name"] == "灯塔守望"
    assert isolated_db.list_pending_internalization_events(seeded_user) == []


@pytest.mark.asyncio
async def test_ephemeral_turn_never_advances_or_consumes(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    # add a second researching thought that only the ephemeral message hits
    second_uth = _seed_thought(
        isolated_db,
        user_id=seeded_user,
        thought_definition_id="tdf_gull",
        name="海鸥信使",
        progress=2,
        required_progress=10,
        triggers=["海鸥", "风暴"],
    )
    runtime = _make_runtime(mock_memory_store)

    result = await runtime.observe(
        seeded_user, "风暴里飞过一只海鸥", save_policy="ephemeral"
    )
    # displayed but never consumed
    assert result.internalization_events == []

    payload = isolated_db.get_runtime_thought_payload(second_uth, seeded_user)
    assert payload["progress"] == 2  # unchanged
    assert payload["state"] == "researching"
    assert isolated_db.list_pending_internalization_events(seeded_user) == []

    # cached session is untouched by the ephemeral turn
    session = runtime.agent_manager.get_session(seeded_user)
    gull = next(t for t in session.user_psyche.thoughts if t.name == "海鸥信使")
    assert gull.progress == 2
    assert gull.state == ThoughtState.RESEARCHING


# ---------------------------------------------------------------------------
# Reliability fixes (review round 2): in-transaction idempotency, save
# persists the full turn before acknowledging, resonance event surfaced.
# ---------------------------------------------------------------------------


class TestInTransactionIdempotency:
    def test_advance_replay_with_same_key_applies_once(
        self, isolated_db, seeded_user
    ):
        uth = _seed_thought(
            isolated_db,
            user_id=seeded_user,
            thought_definition_id="tdf_idem",
            name="幂等测试",
            progress=2,
            required_progress=10,
            triggers=["雾灯"],
        )
        key = "user-1:turn-9:advance_thought_research"

        first = isolated_db.advance_thought_research(
            seeded_user, uth, idempotency_key=key
        )
        replay = isolated_db.advance_thought_research(
            seeded_user, uth, idempotency_key=key
        )

        assert first["status"] == "applied"
        assert first["progress"] == 3
        assert replay["status"] == "already_applied"
        # replay must not advance again
        payload = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        assert payload["progress"] == 3

    def test_activation_replay_with_same_key_applies_once(
        self, isolated_db, seeded_user
    ):
        uth = _seed_thought(
            isolated_db,
            user_id=seeded_user,
            thought_definition_id="tdf_idem_act",
            name="激活幂等",
            progress=10,
            required_progress=10,
            triggers=["雾灯"],
        )
        from inland_empire.persistence.sqlite.user_thought_repo import (
            set_user_thought_state as provision_set_user_thought_state,
        )

        provision_set_user_thought_state(uth, seeded_user, "internalized")
        key = "user-1:turn-9:record_thought_activation"

        first = isolated_db.increment_user_thought_activation(
            uth, seeded_user, idempotency_key=key
        )
        replay = isolated_db.increment_user_thought_activation(
            uth, seeded_user, idempotency_key=key
        )

        assert first["status"] == "applied"
        assert replay["status"] == "already_applied"
        payload = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        assert payload["activated_count"] == 1


@pytest.mark.asyncio
async def test_save_persists_full_turn_before_acknowledging(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)

    await runtime.observe(seeded_user, MATCH_MESSAGE, save_policy="save")
    assert len(isolated_db.list_pending_internalization_events(seeded_user)) == 1

    # Turn 2 save: the turn is durably persisted (user + assistant messages)
    # before the surfaced event is acknowledged.
    await runtime.observe(seeded_user, MATCH_MESSAGE, save_policy="save")
    history = isolated_db.get_chat_history(seeded_user, limit=10, order="ASC")
    assert [row["role"] for row in history] == ["user", "assistant", "user", "assistant"]
    assert history[-1]["content"] == "ok"  # the stubbed synthesis response
    assert isolated_db.list_pending_internalization_events(seeded_user) == []


@pytest.mark.asyncio
async def test_resonance_event_surfaced_in_observation_result(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)

    result = await runtime.observe(seeded_user, MATCH_MESSAGE, save_policy="save")

    event = result.thought_research_resonance_event
    assert event is not None
    assert event["name"] == "灯塔守望"
    assert event["progress_before"] == 4
    assert event["required_progress"] == 5


# ---------------------------------------------------------------------------
# Review round 3: claim-first idempotency under concurrency, always-hydrate
# context, and full-save parity with the CLI.
# ---------------------------------------------------------------------------


class TestConcurrentSameKeyClaim:
    def test_sqlite_concurrent_same_key_applies_once(
        self, isolated_db, seeded_user
    ):
        import threading

        uth = _seed_thought(
            isolated_db,
            user_id=seeded_user,
            thought_definition_id="tdf_conc",
            name="并发测试",
            progress=2,
            required_progress=10,
            triggers=["雾灯"],
        )
        key = "conc:turn-1:advance_thought_research"
        results: list[dict | None] = []
        barrier = threading.Barrier(2)

        def worker() -> None:
            barrier.wait()
            results.append(
                isolated_db.advance_thought_research(
                    seeded_user, uth, idempotency_key=key
                )
            )

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        statuses = sorted(r["status"] for r in results if r)
        assert statuses == ["already_applied", "applied"]
        payload = isolated_db.get_runtime_thought_payload(uth, seeded_user)
        assert payload["progress"] == 3  # exactly one +1


@pytest.mark.asyncio
async def test_ephemeral_hydrates_context_but_writes_nothing(isolated_db):
    from unittest.mock import AsyncMock, MagicMock

    from inland_empire.agent import ObservationResult

    user_id = isolated_db.create_user("hydration_persona", "hash")
    isolated_db.save_message(user_id, "user", "earlier message", env_context={})
    isolated_db.save_message(
        user_id,
        "assistant",
        "earlier reply",
        [
            {"skill_name": "Logic", "intent": "分析"},
        ],
        env_context={},
    )

    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_result = ObservationResult(
        content="x",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=[],
        response="ok",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
    )
    fake_session.observe = AsyncMock(return_value=fake_result)
    fake_manager = MagicMock()
    fake_manager.get_session.return_value = fake_session

    runtime = AgentRuntime(agent_manager=fake_manager)
    with patch("inland_empire.persistence.runtime_store.save_message") as save_message:
        result = await runtime.observe(user_id, "hello", save_policy="ephemeral")

    kwargs = fake_session.observe.call_args.kwargs
    assert kwargs["chat_history"] == [
        {"role": "user", "content": "earlier message"},
        {"role": "assistant", "content": "earlier reply"},
    ]
    assert isinstance(kwargs["user_memory_context"], dict)
    assert kwargs["last_turn_intents"] == [{"skill": "Logic", "intent": "分析"}]
    assert kwargs["internalization_events"] == []
    save_message.assert_not_called()
    assert result.response == "ok"


@pytest.mark.asyncio
async def test_save_persists_full_turn_like_cli(
    isolated_db, seeded_user, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)

    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ) as memory_pipeline:
        await runtime.observe(
            seeded_user,
            MATCH_MESSAGE,
            save_policy="save",
            source={
                "platform": "test-platform",
                "ip_address": "203.0.113.42",
                "location": {"city": "杭州", "latitude": 30.274},
            },
        )

    history = isolated_db.get_chat_history(seeded_user, limit=10, order="ASC")
    assert [row["role"] for row in history] == ["user", "assistant"]
    # the caller's source is preserved in message env_context
    from inland_empire.persistence.sqlite.connection import get_db

    with get_db() as conn:
        row = conn.execute(
            "SELECT env_context FROM chat_messages WHERE role = 'user'"
        ).fetchone()
    persisted_context = json.loads(row["env_context"])
    assert persisted_context == {
        "source": "test-platform",
        "location": {"city": "杭州"},
    }

    # Visible save path only durably enqueues maintenance; extraction is run by
    # the external worker and cannot delay this response.
    memory_pipeline.assert_not_called()
    with get_db() as conn:
        job = conn.execute(
            "SELECT status, user_message_id FROM memory_maintenance_jobs"
        ).fetchone()
    assert dict(job) == {"status": "pending", "user_message_id": history[0]["id"]}


# ---------------------------------------------------------------------------
# AgentRuntime entry (P1-1): the real adapter entry falls back to a transient
# session on ephemeral turns for uninitialized personas, and save requires an
# initialized persona.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ephemeral_falls_back_to_default_session_for_unknown_persona(
    isolated_db, mock_memory_store, silent_graph_nodes
):
    runtime = _make_runtime(mock_memory_store)
    # persona was never initialized
    result = await runtime.observe(
        "brand_new_persona", "hello", save_policy="ephemeral"
    )
    assert result.response == "ok"


@pytest.mark.asyncio
async def test_save_requires_initialized_persona(
    isolated_db, mock_memory_store, silent_graph_nodes
):
    from inland_empire.managers.agent_manager import SessionNotFoundError

    runtime = _make_runtime(mock_memory_store)
    with pytest.raises(SessionNotFoundError):
        await runtime.observe(
            "brand_new_persona", "hello", save_policy="save"
        )


@pytest.mark.asyncio
async def test_ephemeral_passes_pending_events_into_turn(isolated_db):
    from unittest.mock import AsyncMock, MagicMock

    from inland_empire.agent import ObservationResult
    from inland_empire.persistence.sqlite.connection import get_db

    user_id = isolated_db.create_user("hydration_persona", "hash")
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO thought_internalization_events (
                event_id, user_id, user_thought_id, thought_name, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            ("evt_pending", user_id, "uth_pending", "灯塔守望", "2026-08-15T00:00:00+00:00"),
        )

    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_result = ObservationResult(
        content="x",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=[],
        response="ok",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
    )
    fake_session.observe = AsyncMock(return_value=fake_result)
    fake_manager = MagicMock()
    fake_manager.get_session.return_value = fake_session

    runtime = AgentRuntime(agent_manager=fake_manager)
    await runtime.observe(user_id, "hello", save_policy="ephemeral")

    kwargs = fake_session.observe.call_args.kwargs
    assert kwargs["internalization_events"] == [
        {
            "event_id": "evt_pending",
            "user_thought_id": "uth_pending",
            "thought_name": "灯塔守望",
            "created_at": "2026-08-15T00:00:00+00:00",
        }
    ]
    assert fake_result.internalization_events == [
        {
            "event_id": "evt_pending",
            "user_thought_id": "uth_pending",
            "thought_name": "灯塔守望",
            "created_at": "2026-08-15T00:00:00+00:00",
        }
    ]
    # ephemeral never consumes the event
    assert isolated_db.list_pending_internalization_events(user_id) == [
        {
            "event_id": "evt_pending",
            "user_thought_id": "uth_pending",
            "thought_name": "灯塔守望",
            "created_at": "2026-08-15T00:00:00+00:00",
        }
    ]


@pytest.mark.asyncio
async def test_only_surface_limit_events_are_surfaced_and_acked(isolated_db):
    from unittest.mock import AsyncMock, MagicMock

    from inland_empire.agent import ObservationResult
    from inland_empire.persistence.sqlite.connection import get_db

    user_id = isolated_db.create_user("hydration_persona", "hash")
    with get_db() as conn:
        for i in range(1, 5):
            conn.execute(
                """
                INSERT INTO thought_internalization_events (
                    event_id, user_id, user_thought_id, thought_name, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"evt_{i}",
                    user_id,
                    f"uth_{i}",
                    f"念头{i}",
                    f"2026-08-15T00:00:0{i}+00:00",
                ),
            )

    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_result = ObservationResult(
        content="x",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=[],
        response="ok",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
    )
    fake_session.observe = AsyncMock(return_value=fake_result)
    fake_manager = MagicMock()
    fake_manager.get_session.return_value = fake_session

    runtime = AgentRuntime(agent_manager=fake_manager)
    await runtime.observe(user_id, "hello", save_policy="ephemeral")

    surfaced = fake_session.observe.call_args.kwargs["internalization_events"]
    assert [e["event_id"] for e in surfaced] == ["evt_1", "evt_2", "evt_3"]
    assert [e["event_id"] for e in fake_result.internalization_events] == [
        "evt_1",
        "evt_2",
        "evt_3",
    ]
    # ephemeral never consumes: all four stay pending
    assert len(isolated_db.list_pending_internalization_events(user_id)) == 4

    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        await runtime.observe(user_id, "hello", save_policy="save")

    # only the surfaced batch (3 of 4) is acknowledged; the rest stay pending
    remaining = isolated_db.list_pending_internalization_events(user_id)
    assert [e["event_id"] for e in remaining] == ["evt_4"]


@pytest.mark.asyncio
async def test_save_turn_refreshes_real_skill_stats(isolated_db):
    from unittest.mock import AsyncMock, MagicMock

    from inland_empire.agent import ObservationResult

    user_id = isolated_db.create_user("skills_persona", "hash")
    isolated_db.upsert_user_skill_stats(
        user_id=user_id, skill_name="Logic", activated_count=3
    )

    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_result = ObservationResult(
        content="x",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=["Logic"],
        resonated_skill="Shivers",
        monologues=[],
        response="ok",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
        user_psyche_snapshot={"thoughts": [], "attributes": {}, "skill_stats": {}},
    )
    fake_session.observe = AsyncMock(return_value=fake_result)
    fake_manager = MagicMock()
    fake_manager.get_session.return_value = fake_session

    runtime = AgentRuntime(agent_manager=fake_manager)
    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        await runtime.observe(user_id, "hello", save_policy="save")

    stats = fake_result.user_psyche_snapshot["skill_stats"]
    assert stats["Logic"]["activated_count"] == 4  # 3 + this turn
    assert stats["Shivers"]["resonated_count"] == 1


@pytest.mark.asyncio
async def test_skill_stats_db_hydrate_save_reload(
    isolated_db, mock_memory_store, silent_graph_nodes
):
    from unittest.mock import AsyncMock

    from inland_empire.agent import ObservationResult

    user_id = isolated_db.create_user("stats_hydration", "hash")
    runtime = _make_runtime(mock_memory_store)

    # fresh persona: no stats anywhere
    session = runtime.agent_manager.get_session(user_id)
    assert session.user_psyche.skill_stats == {}
    assert session._build_psyche_snapshot()["skill_stats"] == {}

    # hydrate from DB after seeding counters
    isolated_db.upsert_user_skill_stats(
        user_id=user_id,
        skill_name="Logic",
        activated_count=3,
        resonated_count=1,
        last_activated_at="2026-08-01T00:00:00+00:00",
        last_resonated_at="2026-08-02T00:00:00+00:00",
    )
    runtime.agent_manager.clear_session(user_id)
    session2 = runtime.agent_manager.get_session(user_id)
    assert session2.user_psyche.skill_stats["Logic"].activated_count == 3
    snapshot2 = session2._build_psyche_snapshot()["skill_stats"]["Logic"]
    assert snapshot2 == {
        "activated_count": 3,
        "resonated_count": 1,
        "last_activated_at": "2026-08-01T00:00:00+00:00",
        "last_resonated_at": "2026-08-02T00:00:00+00:00",
    }
    assert "skill_name" not in snapshot2  # canonical shape matches DB output

    # save a turn with real increments, then invalidate + reload from DB
    fake_result = ObservationResult(
        content="x",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=["Logic"],
        resonated_skill="Shivers",
        monologues=[],
        response="ok",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
        user_psyche_snapshot={"thoughts": [], "attributes": {}, "skill_stats": {}},
    )
    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_session.observe = AsyncMock(return_value=fake_result)
    runtime.agent_manager._sessions[user_id] = fake_session

    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        await runtime.observe(user_id, "hello", save_policy="save")

    snapshot_stats = fake_result.user_psyche_snapshot["skill_stats"]
    assert snapshot_stats["Logic"]["activated_count"] == 4
    assert snapshot_stats["Logic"]["last_activated_at"]  # updated this turn
    assert snapshot_stats["Shivers"]["resonated_count"] == 1
    assert snapshot_stats["Shivers"]["last_resonated_at"]

    session3 = runtime.agent_manager.get_session(user_id)
    reloaded = session3.user_psyche.skill_stats
    assert reloaded["Logic"].activated_count == 4  # 3 + this turn
    assert reloaded["Logic"].resonated_count == 1
    assert reloaded["Logic"].last_activated_at is not None
    assert reloaded["Shivers"].resonated_count == 1
    assert reloaded["Shivers"].last_resonated_at is not None


@pytest.mark.asyncio
async def test_safety_turn_does_not_acknowledge_surfaced_events(isolated_db):
    from unittest.mock import AsyncMock, MagicMock

    from inland_empire.agent import ObservationResult
    from inland_empire.persistence.sqlite.connection import get_db

    user_id = isolated_db.create_user("safety_event_user", "hash")
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO thought_internalization_events (
                event_id, user_id, user_thought_id, thought_name, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            ("evt_safety", user_id, "uth_safety", "灯塔守望", "2026-08-15T00:00:00+00:00"),
        )

    def _make_result(safety_triggered: bool) -> ObservationResult:
        return ObservationResult(
            content="x",
            safety={
                "triggered": safety_triggered,
                "severity": "high" if safety_triggered else "none",
                "style_mode": "normal",
                "confidence": 0.0,
                "rationale": "",
                "signals": [],
            },
            thought_activation=None,
            response_mode="dramatic",
            needs_background=False,
            background_context={},
            active_skills=[],
            resonated_skill=None,
            monologues=[],
            response="ok",
            detected_entities=[],
            evolution_thought_id=None,
            compose_plan={},
            turn_trace={},
        )

    fake_session = MagicMock()
    fake_session.persona_id = user_id
    fake_session.observe = AsyncMock(return_value=_make_result(safety_triggered=True))
    fake_manager = MagicMock()
    fake_manager.get_session.return_value = fake_session

    runtime = AgentRuntime(agent_manager=fake_manager)
    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        await runtime.observe(user_id, "hello", save_policy="save")
    assert len(isolated_db.list_pending_internalization_events(user_id)) == 1

    fake_session.observe = AsyncMock(return_value=_make_result(safety_triggered=False))
    with patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        await runtime.observe(user_id, "hello", save_policy="save")
    assert isolated_db.list_pending_internalization_events(user_id) == []
