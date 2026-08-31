"""Phase-0 contracts for framework-neutral cognitive pipeline execution."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from inland_empire.cognitive.accumulator import CognitiveRunAccumulator
from inland_empire.cognitive.contracts import CognitivePipeline
from inland_empire.cognitive.pipelines.factory import build_cognitive_pipeline
from inland_empire.cognitive.pipelines.langgraph import LangGraphPipeline
from inland_empire.cognitive.pipelines.plain import PlainPythonPipeline
from inland_empire.runtime.effects import EffectIntent


def test_accumulator_preserves_engine_independent_turn_contract():
    effect = EffectIntent(
        kind="record_thought_activation",
        payload={"user_thought_id": "uth_contract"},
        idempotency_key="persona:turn:record_thought_activation",
    )
    accumulator = CognitiveRunAccumulator(
        {
            "response_mode": "dramatic",
            "needs_background": False,
            "turn_trace": {"route": {"mode": "expressive"}},
            "internal_monologues": [],
            "effect_intents": [],
        }
    )

    accumulator.record("routing", {"active_skills": ["Logic", "Empathy"]})
    accumulator.record("resonance", {"resonated_skill": "Empathy"})
    accumulator.record(
        "thought_activation",
        {
            "thought_activation_event": {"user_thought_id": "uth_contract"},
            "effect_intents": [effect],
            "turn_trace": {"thought_activation": {"matched": True}},
        },
    )
    accumulator.record(
        "synthesis",
        {
            "response": "The voices agree for once.",
            "internal_monologues": [{"skill_name": "Empathy"}],
            "compose_plan": {"mode": "polyphonic"},
            "turn_trace": {"stages": ["synthesis"]},
        },
    )

    result = accumulator.finish()

    assert result.response == "The voices agree for once."
    assert result.active_skills == ["Logic", "Empathy"]
    assert result.resonated_skill == "Empathy"
    assert result.effects == [effect]
    assert result.monologues == [{"skill_name": "Empathy"}]
    assert result.accumulated_fields["response_mode"] == "dramatic"
    assert result.accumulated_fields["thought_activation_event"] == {
        "user_thought_id": "uth_contract"
    }
    assert result.accumulated_fields["compose_plan"] == {"mode": "polyphonic"}
    assert result.turn_trace["route"]["mode"] == "expressive"
    assert result.turn_trace["thought_activation"]["matched"] is True
    assert result.state["effect_intents"] == [effect]


def test_cognitive_pipeline_protocol_is_runtime_checkable():
    class FakePipeline:
        name = "fake"

        async def run(self, initial_state):
            return CognitiveRunAccumulator(initial_state).finish()

    assert isinstance(FakePipeline(), CognitivePipeline)


def test_validated_factory_can_select_plain_pipeline():
    psyche = MagicMock()
    psyche.user_id = "factory-persona"
    pipeline = build_cognitive_pipeline(
        user_psyche=psyche,
        memory_store=MagicMock(),
        thought_cabinet=MagicMock(),
        tool_registry=MagicMock(),
        engine="plain",
    )

    assert isinstance(pipeline, PlainPythonPipeline)
    assert pipeline.name == "plain"


@pytest.mark.asyncio
async def test_langgraph_pipeline_adapts_graph_updates_to_shared_result():
    async def stub_astream(_initial_state):
        yield {"routing": {"active_skills": ["Logic"]}}
        yield {
            "synthesis": {
                "response": "A stable boundary.",
                "internal_monologues": [{"skill_name": "Logic"}],
                "turn_trace": {"stages": ["synthesis"]},
            }
        }

    graph = MagicMock()
    graph.astream = stub_astream
    with patch(
        "inland_empire.cognitive.pipelines.langgraph.build_graph",
        return_value=graph,
    ):
        pipeline = LangGraphPipeline(
            user_psyche=MagicMock(),
            memory_store=MagicMock(),
            thought_cabinet=MagicMock(),
        )

    result = await pipeline.run(
        {
            "response_mode": "dramatic",
            "turn_trace": {},
            "internal_monologues": [],
            "effect_intents": [],
        }
    )

    assert pipeline.name == "langgraph"
    assert result.response == "A stable boundary."
    assert result.active_skills == ["Logic"]
    assert result.monologues == [{"skill_name": "Logic"}]
    assert result.turn_trace["stages"] == ["synthesis"]


def test_langgraph_imports_are_confined_to_adapter_and_transitional_graph():
    src_root = Path(__file__).resolve().parents[1] / "src" / "inland_empire"
    allowed = {
        Path("cognitive/pipelines/langgraph.py"),
        Path("core/graph.py"),
    }
    offenders: list[str] = []

    for path in src_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports_langgraph = any(
            (
                isinstance(node, ast.Import)
                and any(alias.name.startswith("langgraph") for alias in node.names)
            )
            or (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and (node.module or "").startswith("langgraph")
            )
            for node in ast.walk(tree)
        )
        relative = path.relative_to(src_root)
        if imports_langgraph and relative not in allowed:
            offenders.append(str(relative))

    assert offenders == []


def test_psyche_domain_model_has_no_compiled_graph_holder():
    from inland_empire.core import psyche_model

    assert not hasattr(psyche_model, "UserSession")
    assert "agent_graph" not in psyche_model.UserPsyche.model_fields
