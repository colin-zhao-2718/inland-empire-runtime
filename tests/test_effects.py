"""Tests for effect intent separation — default observe() must not write to DB."""

from unittest.mock import MagicMock, patch

import pytest

from inland_empire.agent import AgentSession
from inland_empire.cognitive.accumulator import CognitiveRunAccumulator
from inland_empire.core.psyche_model import BaseAttributes, UserPsyche
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.runtime.effects import EffectIntent, RuntimeStoreEffectApplier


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


@pytest.fixture
def ephemeral_session():
    """Build an AgentSession with no storage backing."""
    psyche = UserPsyche(
        user_id="test-no-write",
        base_attributes=BaseAttributes(),
        thoughts=[],
    )
    memory_store = MagicMock()
    return AgentSession(
        persona_id="test-no-write",
        user_psyche=psyche,
        memory_store=memory_store,
        thought_cabinet=ThoughtCabinet(interval=3),
        pipeline=StubCognitivePipeline(),
    )


def _mock_response_analysis() -> MagicMock:
    return MagicMock(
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


def _assert_no_writes_called(*mocks: MagicMock) -> None:
    for mock in mocks:
        mock.assert_not_called()


@pytest.mark.asyncio
async def test_default_observe_does_not_write_to_database(ephemeral_session):
    """Default observe() must not call any persistence write methods."""

    async def stub_astream(_state):
        yield {
            "synthesis": {
                "response": "No persistence from cognition.",
                "internal_monologues": [],
                "turn_trace": {},
            }
        }

    ephemeral_session.pipeline.astream = stub_astream

    with (
        patch("inland_empire.persistence.runtime_store.save_message") as save_message,
        patch(
            "inland_empire.persistence.runtime_store.increment_user_thought_activation"
        ) as increment_thought_activation,
        patch(
            "inland_empire.persistence.runtime_store.update_user_thoughts"
        ) as update_user_thoughts,
        patch(
            "inland_empire.persistence.runtime_store.increment_skill_usage"
        ) as increment_skill_usage,
        patch(
            "inland_empire.agent.analyze_response_mode",
            return_value=_mock_response_analysis(),
        ),
    ):
        result = await ephemeral_session.observe("test message")

    _assert_no_writes_called(
        save_message,
        increment_thought_activation,
        update_user_thoughts,
        increment_skill_usage,
    )
    assert isinstance(result.effects, list)


@pytest.mark.asyncio
async def test_observe_collects_thought_activation_effect_without_database_write(
    ephemeral_session,
):
    """Thought activation should emit an EffectIntent without writing during observe()."""
    effect = EffectIntent(
        kind="record_thought_activation",
        payload={
            "user_thought_id": "user-thought-1",
            "thought_name": "No Write Thought",
        },
        idempotency_key="test-no-write::user-thought-1:record_thought_activation",
        phase="post_turn",
    )

    async def stub_astream(_state):
        yield {
            "thought_activation": {
                "thought_activation_event": {
                    "user_thought_id": "user-thought-1",
                    "name": "No Write Thought",
                },
                "effect_intents": [effect],
                "internal_monologues": [],
                "turn_trace": {},
            }
        }
        yield {
            "synthesis": {
                "response": "The thought surfaced, but storage stayed quiet.",
                "internal_monologues": [],
                "turn_trace": {},
            }
        }

    ephemeral_session.pipeline.astream = stub_astream

    with (
        patch("inland_empire.persistence.runtime_store.save_message") as save_message,
        patch(
            "inland_empire.persistence.runtime_store.increment_user_thought_activation"
        ) as increment_thought_activation,
        patch(
            "inland_empire.persistence.runtime_store.update_user_thoughts"
        ) as update_user_thoughts,
        patch(
            "inland_empire.persistence.runtime_store.increment_skill_usage"
        ) as increment_skill_usage,
        patch(
            "inland_empire.agent.analyze_response_mode",
            return_value=_mock_response_analysis(),
        ),
    ):
        result = await ephemeral_session.observe("test message")

    _assert_no_writes_called(
        save_message,
        increment_thought_activation,
        update_user_thoughts,
        increment_skill_usage,
    )
    assert len(result.effects) == 1
    assert result.effects[0].kind == "record_thought_activation"
    assert result.effects[0].payload["user_thought_id"] == "user-thought-1"
    assert result.effects[0].phase == "post_turn"


def test_effect_applier_passes_idempotency_key_and_skips_metadata_write():
    """The applier hands the idempotency key to the repo function; the applied-
    effect marker is written by the repo inside the effect's own transaction
    (crash between effect and marker can no longer double-apply)."""
    effect = EffectIntent(
        kind="record_thought_activation",
        payload={"user_thought_id": "uth-1"},
        idempotency_key="user-1:turn-1:record_thought_activation",
    )

    with (
        patch(
            "inland_empire.persistence.runtime_store.get_runtime_metadata",
            return_value=None,
        ),
        patch(
            "inland_empire.persistence.runtime_store.set_runtime_metadata"
        ) as set_metadata,
        patch(
            "inland_empire.persistence.runtime_store.increment_user_thought_activation",
            return_value={"status": "applied"},
        ) as increment,
    ):
        results = RuntimeStoreEffectApplier("user-1").apply([effect])

    increment.assert_called_once_with(
        "uth-1",
        "user-1",
        idempotency_key="user-1:turn-1:record_thought_activation",
    )
    set_metadata.assert_not_called()
    assert results["record_thought_activation"]["status"] == "applied"
