"""Tests for the AgentSession and AgentManager interfaces.

These tests verify the agent boundary — construction, caching, result
contract — without running the full cognitive graph (which requires LLM
calls tested elsewhere).
"""

from unittest.mock import MagicMock, patch

import pytest

from inland_empire.agent import AgentSession, ObservationResult
from inland_empire.cognitive.accumulator import CognitiveRunAccumulator
from inland_empire.core.psyche_model import (
    BaseAttributes,
    Thought,
    UserPsyche,
    UserSkillStats,
)
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.managers.agent_manager import AgentManager


class StubCognitivePipeline:
    name = "stub"

    def __init__(self):
        async def empty_stream(_state):
            if False:
                yield {}

        self.astream = empty_stream

    async def run(self, initial_state):
        accumulator = CognitiveRunAccumulator(initial_state)
        async for output in self.astream(initial_state):
            for node_name, node_data in output.items():
                accumulator.record(node_name, node_data)
        return accumulator.finish()

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_memory_store():
    store = MagicMock()
    store.query_user_thought_triggers.return_value = None
    store.sync_user_thought_triggers.return_value = None
    store.count.return_value = 0
    return store


@pytest.fixture
def psyche():
    return UserPsyche(
        user_id="test_persona",
        base_attributes=BaseAttributes(intellect=4, psyche=5, physique=2, motorics=3),
        thoughts=[],
    )


@pytest.fixture
def agent_session(psyche, mock_memory_store):
    """AgentSession with an injected framework-neutral test pipeline."""
    return AgentSession(
        persona_id="test_persona",
        user_psyche=psyche,
        memory_store=mock_memory_store,
        thought_cabinet=ThoughtCabinet(interval=3),
        pipeline=StubCognitivePipeline(),
    )


# ---------------------------------------------------------------------------
# ObservationResult contract
# ---------------------------------------------------------------------------


class TestObservationResult:
    def test_has_expected_fields(self):
        result = ObservationResult(
            content="hello",
            safety={"triggered": False, "severity": "none", "style_mode": "normal",
                    "confidence": 0.0, "rationale": "", "signals": []},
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
            user_psyche_snapshot={"thoughts": [], "attributes": {}, "skill_stats": {}},
        )
        assert result.response == "ok"
        assert result.active_skills == []
        assert result.safety["triggered"] is False

    def test_default_snapshot(self):
        result = ObservationResult(
            content="test",
            safety={"triggered": False, "severity": "none", "style_mode": "normal",
                    "confidence": 0.0, "rationale": "", "signals": []},
            thought_activation=None,
            response_mode="dramatic",
            needs_background=False,
            background_context={},
            active_skills=[],
            resonated_skill=None,
            monologues=[],
            response="",
            detected_entities=[],
            evolution_thought_id=None,
            compose_plan={},
            turn_trace={},
        )
        assert result.user_psyche_snapshot == {}


# ---------------------------------------------------------------------------
# AgentSession construction
# ---------------------------------------------------------------------------


class TestAgentSessionConstruction:
    def test_has_expected_attributes(self, agent_session):
        assert agent_session.persona_id == "test_persona"
        assert agent_session.user_psyche is not None
        assert agent_session.pipeline is not None
        assert agent_session.pipeline.name == "stub"
        assert not hasattr(agent_session, "agent_graph")
        assert agent_session.memory_store is not None
        assert agent_session.thought_cabinet is not None

    def test_psyche_attributes_preserved(self, agent_session):
        attrs = agent_session.user_psyche.base_attributes
        assert attrs.intellect == 4
        assert attrs.psyche == 5


# ---------------------------------------------------------------------------
# observe() — with mocked graph
# ---------------------------------------------------------------------------


class TestObserve:
    @pytest.mark.asyncio
    async def test_observe_returns_result_with_mocked_graph(
        self, agent_session, mock_memory_store
    ):
        """observe() should return an ObservationResult when the graph yields data."""
        mock_memory_store.query_user_thought_triggers.return_value = None

        # Set up the stub graph to yield one node output
        async def stub_astream(_state):
            yield {"routing": {"active_skills": ["Logic"]}}
            yield {"resonance": {"resonated_skill": "Logic"}}
            yield {
                "synthesis": {
                    "response": "The ledger stays balanced.",
                    "internal_monologues": [
                        {"skill_name": "Logic", "attribute": "Intellect",
                         "dice_roll": "2d6+4=12", "passed": True,
                         "content": "Everything adds up.", "intent": "analyze",
                         "role": "chorus", "confidence": 0.9, "world_claim": "",
                         "judgment": "", "reasons": [], "uncertainty": "",
                         "voice_line": "Everything adds up.", "emotional_function": ""}
                    ],
                    "evolution_thought_id": None,
                    "detected_entities": [],
                    "needs_background": False,
                    "background_context": {},
                    "response_mode": "dramatic",
                    "thought_activation_event": None,
                    "compose_plan": {},
                    "safety_triggered": False,
                    "safety_severity": "none",
                    "safety_style_mode": "normal",
                    "safety_confidence": 0.0,
                    "safety_rationale": "",
                    "safety_signals": [],
                    "turn_trace": {},
                }
            }

        agent_session.pipeline.astream = stub_astream

        with patch("inland_empire.agent.analyze_response_mode") as mock_analyze:
            mock_analyze.return_value = MagicMock(
                needs_background=False,
                background_types=[],
                factuality_mode="none",
                time_sensitivity="low",
                preferred_skills=["Logic"],
                preferred_chorus_skills=["Inland Empire"],
                response_mode="dramatic",
                direct_answer_required=False,
                disable_lore_context=False,
                question_signals=[],
            )
            result = await agent_session.observe("Hello, world!")

        assert isinstance(result, ObservationResult)
        assert result.content == "Hello, world!"
        assert result.response == "The ledger stays balanced."
        assert "Logic" in result.active_skills
        assert result.resonated_skill == "Logic"
        assert len(result.monologues) == 1
        assert result.monologues[0]["skill_name"] == "Logic"
        metrics = result.turn_trace.get("metrics") or {}
        assert metrics["llm_call_count"] == 0
        assert metrics["turn_latency_ms"] >= 0
        for key in (
            "retry_count",
            "fallback_count",
            "skill_pair_max_cosine",
            "synthesis_voice_overlap",
            "voice_lengths",
        ):
            assert key in metrics

    @pytest.mark.asyncio
    async def test_observe_safety_crisis_short_circuit(
        self, agent_session, mock_memory_store
    ):
        """When safety triggers, the result should reflect it."""
        mock_memory_store.query_user_thought_triggers.return_value = None

        async def stub_astream(_state):
            yield {"safety": {
                "safety_short_circuit": True,
                "safety_override": "Please seek help.",
                "safety_severity": "critical",
                "safety_style_mode": "crisis",
                "safety_confidence": 1.0,
                "safety_rationale": "",
                "safety_signals": [],
            }}
            yield {"crisis_response": {
                "response": "Please seek help immediately.",
                "internal_monologues": [],
                "evolution_thought_id": None,
                "safety_triggered": True,
                "safety_severity": "critical",
                "safety_style_mode": "crisis",
                "safety_confidence": 1.0,
                "safety_rationale": "",
                "safety_signals": [],
                "safety_short_circuit": True,
                "needs_background": False,
                "background_context": {},
                "response_mode": "freeform",
                "detected_entities": [],
                "thought_activation_event": None,
                "compose_plan": {},
                "turn_trace": {},
            }}

        agent_session.pipeline.astream = stub_astream

        with patch("inland_empire.agent.analyze_response_mode") as mock_analyze:
            mock_analyze.return_value = MagicMock(
                needs_background=False,
                background_types=[],
                factuality_mode="none",
                time_sensitivity="low",
                preferred_skills=[],
                preferred_chorus_skills=[],
                response_mode="dramatic",
                direct_answer_required=False,
                disable_lore_context=False,
                question_signals=[],
            )
            result = await agent_session.observe("I want to end my life.")

        assert result.safety["triggered"] is True
        assert result.safety["severity"] == "critical"
        assert result.response == "Please seek help immediately."

    @pytest.mark.asyncio
    async def test_observe_passes_chat_history_to_state(
        self, agent_session, mock_memory_store
    ):
        """observe() should forward chat_history into the initial state."""
        states_captured = []

        async def stub_astream(state):
            states_captured.append(dict(state))
            yield {"synthesis": {
                "response": "ok", "internal_monologues": [], "evolution_thought_id": None,
                "needs_background": False, "background_context": {},
                "response_mode": "dramatic", "detected_entities": [],
                "thought_activation_event": None, "compose_plan": {},
                "turn_trace": {}, "safety_triggered": False,
                "safety_severity": "none", "safety_style_mode": "normal",
                "safety_confidence": 0.0, "safety_rationale": "", "safety_signals": [],
                "safety_short_circuit": False,
            }}

        agent_session.pipeline.astream = stub_astream

        with patch("inland_empire.agent.analyze_response_mode") as mock_analyze:
            mock_analyze.return_value = MagicMock(
                needs_background=False,
                background_types=[],
                factuality_mode="none",
                time_sensitivity="low",
                preferred_skills=[],
                preferred_chorus_skills=[],
                response_mode="dramatic",
                direct_answer_required=False,
                disable_lore_context=False,
                question_signals=[],
            )
            await agent_session.observe(
                "hello",
                chat_history=[{"role": "user", "content": "previous turn"}],
            )

        assert len(states_captured) == 1
        assert states_captured[0]["chat_history"] == [
            {"role": "user", "content": "previous turn"}
        ]

    @pytest.mark.asyncio
    async def test_observe_passes_memory_context(
        self, agent_session, mock_memory_store
    ):
        """observe() should forward user_memory_context into the initial state."""
        states_captured = []

        async def stub_astream(state):
            states_captured.append(dict(state))
            yield {"synthesis": {
                "response": "ok", "internal_monologues": [], "evolution_thought_id": None,
                "needs_background": False, "background_context": {},
                "response_mode": "dramatic", "detected_entities": [],
                "thought_activation_event": None, "compose_plan": {},
                "turn_trace": {}, "safety_triggered": False,
                "safety_severity": "none", "safety_style_mode": "normal",
                "safety_confidence": 0.0, "safety_rationale": "", "safety_signals": [],
                "safety_short_circuit": False,
            }}

        agent_session.pipeline.astream = stub_astream

        memory_ctx = {
            "mode": "chat",
            "profile_slots": [{"slot_key": "home", "value": "Revachol"}],
            "memory_entries": [],
        }

        with patch("inland_empire.agent.analyze_response_mode") as mock_analyze:
            mock_analyze.return_value = MagicMock(
                needs_background=False,
                background_types=[],
                factuality_mode="none",
                time_sensitivity="low",
                preferred_skills=[],
                preferred_chorus_skills=[],
                response_mode="dramatic",
                direct_answer_required=False,
                disable_lore_context=False,
                question_signals=[],
            )
            await agent_session.observe("hello", user_memory_context=memory_ctx)

        assert len(states_captured) == 1
        assert states_captured[0]["user_memory_context"] == memory_ctx


# ---------------------------------------------------------------------------
# AgentManager
# ---------------------------------------------------------------------------


class TestAgentManager:
    def test_singleton_exists(self):
        """agent_manager singleton should be importable."""
        from inland_empire.managers.agent_manager import agent_manager
        assert agent_manager is not None
        assert isinstance(agent_manager, AgentManager)

    def test_get_session_for_unknown_persona(self):
        """get_session for a truly unknown persona resolves via the
        auto-create fallback path (SQLite FK is off by default).  In
        Postgres with FK enforcement this would raise; see Codex
        review finding #1."""
        manager = AgentManager()
        session = manager.get_session("unknown_test_persona")
        assert session is not None
        assert session.persona_id == "unknown_test_persona"
        # Clean up
        manager.clear_session("unknown_test_persona")

    def test_clear_session_noop_for_unknown(self):
        manager = AgentManager()
        # Should not raise even if session doesn't exist
        manager.clear_session("nonexistent_persona_12345")

    def test_get_session_caches(self, mock_db):
        """After first get_session, subsequent calls return the cached instance."""
        from inland_empire.core.psyche_model import UserProfile

        profile = UserProfile(
            user_id="cached_test",
            base_attributes=BaseAttributes(),
            thoughts=[],
            has_onboarded=True,
        )
        mock_db["get_user_profile"].return_value = profile

        manager = AgentManager()
        session1 = manager.get_session("cached_test")
        session2 = manager.get_session("cached_test")

        assert session1 is session2

    def test_clear_session_forces_rebuild(self, mock_db):
        from inland_empire.core.psyche_model import UserProfile

        profile = UserProfile(
            user_id="rebuild_test",
            base_attributes=BaseAttributes(),
            thoughts=[],
            has_onboarded=True,
        )
        mock_db["get_user_profile"].return_value = profile

        manager = AgentManager()
        session1 = manager.get_session("rebuild_test")
        manager.clear_session("rebuild_test")
        session2 = manager.get_session("rebuild_test")

        # After clear, should be a new instance
        assert session1 is not session2


# ---------------------------------------------------------------------------
# CLI module smoke test
# ---------------------------------------------------------------------------


    def test_thought_narrative_repair(self, mock_db):
        """AgentManager should repair missing narratives from thought_definitions."""
        from inland_empire.core.psyche_model import UserProfile

        incomplete_thought = Thought(
            id="t_missing",
            name="A Nameless Thought",
            state="discovered",
            progress=0,
            required_progress=5,
        )
        profile = UserProfile(
            user_id="repair_persona",
            base_attributes=BaseAttributes(),
            thoughts=[incomplete_thought],
            has_onboarded=True,
        )

        with (
            patch("inland_empire.managers.agent_manager.database.get_thought_definition", return_value=None),
            patch(
                "inland_empire.managers.agent_manager.database.find_game_seeded_thought_definition",
                return_value={
                    "thought_definition_id": "thought_nameless",
                    "source_type": "game_seeded",
                    "problem": "Repaired problem text",
                    "resolution": "Repaired resolution",
                    "required_progress": 10,
                    "image_prompt": "Repaired image prompt",
                    "trigger_semantics": ["identity", "loss"],
                    "semantic_text_version": "v1",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                },
            ),
            patch("inland_empire.managers.agent_manager.database.update_user_thoughts"),
        ):
            mock_db["get_user_profile"].return_value = profile

            manager = AgentManager()
            session = manager.get_session("repair_persona")

            # The thought should have been repaired
            repaired = session.user_psyche.thoughts[0]
            assert repaired.problem == "Repaired problem text"
            assert repaired.required_progress == 10
            assert repaired.thought_definition_id == "thought_nameless"
            assert repaired.trigger_semantics == ["identity", "loss"]

            manager.clear_session("repair_persona")


class TestCLISmoke:
    def test_cli_module_imports(self):
        """cli module should import without errors."""
        import inland_empire.cli as cli
        assert cli.main is not None
        assert cli.cmd_observe is not None
        assert cli.cmd_status is not None
        assert cli.cmd_thoughts is not None
        assert cli.cmd_init is not None


# ---------------------------------------------------------------------------
# Real skill_stats snapshot (§7.4)
# ---------------------------------------------------------------------------


def test_psyche_snapshot_includes_real_skill_stats(mock_memory_store):
    psyche = UserPsyche(
        user_id="stats_persona",
        skill_stats={
            "Logic": UserSkillStats(
                skill_name="Logic",
                activated_count=7,
                resonated_count=2,
                last_activated_at="2026-08-01T00:00:00+00:00",
            )
        },
    )
    session = AgentSession(
        persona_id="stats_persona",
        user_psyche=psyche,
        memory_store=mock_memory_store,
        thought_cabinet=ThoughtCabinet(interval=3),
        pipeline=StubCognitivePipeline(),
    )

    snapshot = session._build_psyche_snapshot()
    stats = snapshot["skill_stats"]["Logic"]
    assert stats["activated_count"] == 7
    assert stats["resonated_count"] == 2
    assert stats["last_activated_at"] == "2026-08-01T00:00:00+00:00"
