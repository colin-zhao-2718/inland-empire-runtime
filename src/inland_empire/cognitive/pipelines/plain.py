"""Explicit Python implementation of the cognitive control flow."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from inland_empire.cognitive.accumulator import CognitiveRunAccumulator
from inland_empire.cognitive.contracts import (
    CognitiveRunResult,
    CognitiveState,
    StatePatch,
)
from inland_empire.cognitive.routing import (
    route_after_evidence,
    route_after_reality_gate,
    route_after_safety,
    route_after_validation,
)
from inland_empire.core.nodes.cognition import execute_skills_node, route_skills_node
from inland_empire.core.nodes.evidence import (
    evaluate_evidence_node,
    investigation_fallback_node,
    solve_with_evidence_node,
)
from inland_empire.core.nodes.execution import execute_plan_node
from inland_empire.core.nodes.intent_resonance import intent_resonance_node
from inland_empire.core.nodes.narrative import (
    compose_plan_node,
    synthesis_node,
    thought_cabinet_node,
)
from inland_empire.core.nodes.planning import (
    plan_investigation_node,
    validate_plan_node,
)
from inland_empire.core.nodes.reality import background_fetch_node, reality_gate_node
from inland_empire.core.nodes.research_resonance import research_resonance_node
from inland_empire.core.nodes.safety import crisis_response_node, safety_check_node
from inland_empire.core.nodes.thought_activation import thought_activation_node
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.tools.defaults import build_default_tool_registry

NodeResult = StatePatch | Awaitable[StatePatch]
Node = Callable[[CognitiveState], NodeResult]


class PlainPythonPipeline:
    """Run the shared domain nodes with explicit, inspectable Python flow."""

    name = "plain"

    def __init__(
        self,
        *,
        user_psyche: UserPsyche,
        memory_store: Any,
        thought_cabinet: ThoughtCabinet,
        tool_registry: Any | None = None,
        nodes: dict[str, Node] | None = None,
    ) -> None:
        registry = tool_registry or build_default_tool_registry(user_psyche.user_id)
        self._nodes: dict[str, Node] = nodes or {
            "safety": safety_check_node,
            "crisis_response": crisis_response_node,
            "thought_activation": partial(
                thought_activation_node,
                user_psyche=user_psyche,
                memory_store=memory_store,
            ),
            "research_resonance": research_resonance_node,
            "reality_gate": reality_gate_node,
            "background_fetch": background_fetch_node,
            "plan_investigation": partial(plan_investigation_node, tool_registry=registry),
            "validate_plan": partial(validate_plan_node, tool_registry=registry),
            "execute_plan": partial(execute_plan_node, tool_registry=registry),
            "evaluate_evidence": evaluate_evidence_node,
            "investigation_fallback": investigation_fallback_node,
            "solve_with_evidence": solve_with_evidence_node,
            "resonance": intent_resonance_node,
            "routing": partial(route_skills_node, user_psyche=user_psyche),
            "execute_skills": partial(execute_skills_node, user_psyche=user_psyche),
            "thought_cabinet": partial(
                thought_cabinet_node,
                user_psyche=user_psyche,
                thought_cabinet=thought_cabinet,
            ),
            "compose_plan": compose_plan_node,
            "synthesis": partial(synthesis_node, user_psyche=user_psyche),
        }

    async def run(self, initial_state: CognitiveState) -> CognitiveRunResult:
        accumulator = CognitiveRunAccumulator(initial_state)

        async def run_node(name: str) -> None:
            result = self._nodes[name](accumulator.current_state())
            patch = await result if inspect.isawaitable(result) else result
            accumulator.record(name, patch)

        await run_node("safety")
        if route_after_safety(accumulator.current_state()) == "crisis_response":
            await run_node("crisis_response")
            return accumulator.finish()

        await run_node("thought_activation")
        await run_node("research_resonance")
        await run_node("reality_gate")

        if route_after_reality_gate(accumulator.current_state()) == "investigative":
            while True:
                await run_node("plan_investigation")
                await run_node("validate_plan")
                if route_after_validation(accumulator.current_state()) == "plan_failed":
                    await run_node("investigation_fallback")
                    break
                await run_node("execute_plan")
                await run_node("evaluate_evidence")
                evidence_route = route_after_evidence(accumulator.current_state())
                if evidence_route == "replan":
                    continue
                if evidence_route == "solve":
                    await run_node("solve_with_evidence")
                else:
                    await run_node("investigation_fallback")
                break
        else:
            await run_node("background_fetch")
            await run_node("resonance")
            await run_node("routing")
            await run_node("execute_skills")
            await run_node("thought_cabinet")

        await run_node("compose_plan")
        await run_node("synthesis")
        return accumulator.finish()
