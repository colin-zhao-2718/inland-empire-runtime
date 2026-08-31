from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from inland_empire.cognitive.pipelines.langgraph import LangGraphPipeline
from inland_empire.cognitive.pipelines.plain import PlainPythonPipeline
from inland_empire.runtime.effects import EffectIntent


def _node_suite(scenario: str):
    evidence_calls = 0

    def stage(name: str, **values):
        return {**values, "turn_trace": {"stages": [name]}}

    def safety(_state, **_kwargs):
        return stage(
            "safety",
            safety_triggered=scenario == "crisis",
            safety_short_circuit=scenario == "crisis",
        )

    def crisis(_state, **_kwargs):
        return stage("crisis_response", response="crisis")

    activation_effect = EffectIntent(
        kind="record_thought_activation",
        payload={"user_thought_id": "uth-parity"},
        idempotency_key="parity:activation",
    )

    def thought_activation(_state, **_kwargs):
        return stage(
            "thought_activation",
            thought_activation_event={"user_thought_id": "uth-parity"},
            effect_intents=[activation_effect],
        )

    def research(_state, **_kwargs):
        return stage("research_resonance")

    def reality(_state, **_kwargs):
        investigative = scenario.startswith("investigative")
        return stage(
            "reality_gate",
            needs_background=investigative,
            factuality_mode="strict" if investigative else "none",
            time_sensitivity="high" if investigative else "low",
        )

    def background(_state, **_kwargs):
        return stage("background_fetch", background_context={"summary": "local"})

    def plan(_state, **_kwargs):
        return stage("plan_investigation", investigation_plan={"steps": []})

    def validate(_state, **_kwargs):
        return stage(
            "validate_plan",
            plan_valid=scenario != "investigative_validation_failure",
        )

    def execute(_state, **_kwargs):
        return stage("execute_plan", tool_results=[{"ok": True}], all_evidence=["E"])

    def evaluate(_state, **_kwargs):
        nonlocal evidence_calls
        evidence_calls += 1
        if scenario == "investigative_replan_solve" and evidence_calls == 1:
            return stage(
                "evaluate_evidence",
                needs_replan=True,
                evidence_sufficient=False,
                replans_used=1,
            )
        return stage(
            "evaluate_evidence",
            needs_replan=False,
            evidence_sufficient=scenario != "investigative_fallback",
            replans_used=evidence_calls - 1,
        )

    def fallback(_state, **_kwargs):
        return stage("investigation_fallback", response="fallback")

    def solve(_state, **_kwargs):
        return stage("solve_with_evidence", response="grounded")

    def resonance(_state, **_kwargs):
        return stage("resonance", resonated_skill="Empathy")

    def routing(_state, **_kwargs):
        return stage("routing", active_skills=["Logic", "Empathy"])

    monologue = {"skill_name": "Logic", "content": "parity"}

    def execute_skills(_state, **_kwargs):
        return stage("execute_skills", internal_monologues=[monologue])

    def cabinet(_state, **_kwargs):
        return stage("thought_cabinet", evolution_thought_id="thought-parity")

    def compose(_state, **_kwargs):
        return stage("compose_plan", compose_plan={"mode": "parity"})

    def synthesis(state, **_kwargs):
        return stage("synthesis", response=state.get("response") or "expressive")

    return {
        "safety": safety,
        "crisis_response": crisis,
        "thought_activation": thought_activation,
        "research_resonance": research,
        "reality_gate": reality,
        "background_fetch": background,
        "plan_investigation": plan,
        "validate_plan": validate,
        "execute_plan": execute,
        "evaluate_evidence": evaluate,
        "investigation_fallback": fallback,
        "solve_with_evidence": solve,
        "resonance": resonance,
        "routing": routing,
        "execute_skills": execute_skills,
        "thought_cabinet": cabinet,
        "compose_plan": compose,
        "synthesis": synthesis,
    }


def _initial_state():
    return {
        "message": "parity",
        "user_id": "persona-parity",
        "turn_trace": {},
        "internal_monologues": [],
        "effect_intents": [],
        "skill_outputs": [],
        "messages": [],
        "response_mode": "dramatic",
        "replans_used": 0,
        "max_replans": 1,
    }


def _dependencies():
    psyche = MagicMock()
    psyche.user_id = "persona-parity"
    return psyche, MagicMock(), MagicMock(), MagicMock()


async def _run_langgraph(scenario: str):
    nodes = _node_suite(scenario)
    graph_names = {
        "safety": "safety_check_node",
        "crisis_response": "crisis_response_node",
        "thought_activation": "thought_activation_node",
        "research_resonance": "research_resonance_node",
        "reality_gate": "reality_gate_node",
        "background_fetch": "background_fetch_node",
        "plan_investigation": "plan_investigation_node",
        "validate_plan": "validate_plan_node",
        "execute_plan": "execute_plan_node",
        "evaluate_evidence": "evaluate_evidence_node",
        "investigation_fallback": "investigation_fallback_node",
        "solve_with_evidence": "solve_with_evidence_node",
        "resonance": "intent_resonance_node",
        "routing": "route_skills_node",
        "execute_skills": "execute_skills_node",
        "thought_cabinet": "thought_cabinet_node",
        "compose_plan": "compose_plan_node",
        "synthesis": "synthesis_node",
    }
    psyche, memory_store, cabinet, registry = _dependencies()
    with ExitStack() as stack:
        for key, graph_name in graph_names.items():
            stack.enter_context(patch(f"inland_empire.core.graph.{graph_name}", nodes[key]))
        pipeline = LangGraphPipeline(
            user_psyche=psyche,
            memory_store=memory_store,
            thought_cabinet=cabinet,
            tool_registry=registry,
        )
        return await pipeline.run(_initial_state())


async def _run_plain(scenario: str):
    psyche, memory_store, cabinet, registry = _dependencies()
    pipeline = PlainPythonPipeline(
        user_psyche=psyche,
        memory_store=memory_store,
        thought_cabinet=cabinet,
        tool_registry=registry,
        nodes=_node_suite(scenario),
    )
    return await pipeline.run(_initial_state())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "crisis",
        "expressive",
        "investigative_solve",
        "investigative_replan_solve",
        "investigative_fallback",
        "investigative_validation_failure",
    ],
)
async def test_plain_and_langgraph_structural_parity(scenario):
    langgraph = await _run_langgraph(scenario)
    plain = await _run_plain(scenario)

    assert plain.response == langgraph.response
    assert plain.accumulated_fields == langgraph.accumulated_fields
    assert plain.monologues == langgraph.monologues
    assert plain.effects == langgraph.effects
    assert plain.active_skills == langgraph.active_skills
    assert plain.resonated_skill == langgraph.resonated_skill
    assert plain.evolution_thought_id == langgraph.evolution_thought_id
    assert plain.turn_trace == langgraph.turn_trace
