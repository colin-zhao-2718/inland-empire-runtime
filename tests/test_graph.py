import inspect
from unittest.mock import patch

import pytest

from inland_empire.core.graph import build_graph
from inland_empire.core.psyche_model import UserPsyche


def test_build_graph_registers_nodes_in_edge_aligned_order():
    source = inspect.getsource(build_graph)
    expected_order = [
        'workflow.add_node("safety", safety_check_node)',
        'workflow.add_node("crisis_response", crisis_response_node)',
        'workflow.add_node(',
        '        "thought_activation",',
        'workflow.add_node("reality_gate", reality_gate_node)',
        'workflow.add_node("background_fetch", background_fetch_node)',
        'workflow.add_node("resonance", intent_resonance_node)',
        'workflow.add_node("routing", partial(route_skills_node, user_psyche=user_psyche))',
        '        "execute_skills", partial(execute_skills_node, user_psyche=user_psyche)',
        '        "thought_cabinet",',
        'workflow.add_node("compose_plan", compose_plan_node)',
        'workflow.add_node("synthesis", partial(synthesis_node, user_psyche=user_psyche))',
    ]

    cursor = -1
    for snippet in expected_order:
        next_cursor = source.find(snippet, cursor + 1)
        assert next_cursor > cursor, f"missing or out-of-order node registration: {snippet}"
        cursor = next_cursor

    assert '"extract_memories"' not in source
    assert '"profiler"' not in source


@pytest.mark.asyncio
async def test_build_graph_routes_critical_input_to_crisis_response():
    calls = []

    def fake_safety(_state):
        calls.append("safety")
        return {
            "safety_triggered": True,
            "safety_severity": "critical",
            "safety_override": "请立刻联系现实中的人。",
            "safety_confidence": 1.0,
            "safety_rationale": "explicit self-harm intent",
            "safety_signals": ["explicit_self_harm_reference"],
            "safety_style_mode": "crisis",
            "safety_allow_skill_chorus": False,
            "safety_needs_support_resources": True,
            "safety_short_circuit": True,
            "safety_min_response_requirements": ["be_direct"],
        }

    def fake_crisis_response(state):
        calls.append("crisis_response")
        return {
            "response": state["safety_override"],
            "internal_monologues": [],
            "evolution_thought_id": None,
        }

    def should_not_run(_state, **_kwargs):
        raise AssertionError("normal orchestration path should be skipped")

    with (
        patch("inland_empire.core.graph.safety_check_node", side_effect=fake_safety),
        patch("inland_empire.core.graph.crisis_response_node", side_effect=fake_crisis_response),
        patch("inland_empire.core.graph.thought_activation_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.reality_gate_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.background_fetch_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.intent_resonance_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.route_skills_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.execute_skills_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.thought_cabinet_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.compose_plan_node", side_effect=should_not_run),
        patch("inland_empire.core.graph.synthesis_node", side_effect=should_not_run),
    ):
        graph = build_graph(
            user_psyche=UserPsyche(user_id="test_user"),
            memory_store=object(),
            thought_cabinet=object(),
        )

        outputs = []
        async for output in graph.astream({"message": "我今晚想自杀。"}):
            outputs.append(output)

    assert calls == ["safety", "crisis_response"]
    assert outputs[-1]["crisis_response"]["response"] == "请立刻联系现实中的人。"
