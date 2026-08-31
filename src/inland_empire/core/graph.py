"""
Inland Empire Agent — LangGraph StateGraph (Disco Elysium Architecture)
Orchestration Manifest
"""

import logging
from functools import partial

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from inland_empire.cognitive.routing import (
    route_after_evidence,
    route_after_reality_gate,
    route_after_safety,
    route_after_validation,
)
from inland_empire.core.nodes.cognition import (
    execute_skills_node,
    route_skills_node,
)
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
from inland_empire.core.state import AgentState
from inland_empire.tools.defaults import build_default_tool_registry

logger = logging.getLogger(__name__)


def build_graph(
    user_psyche: UserPsyche,
    memory_store,
    thought_cabinet,
    tool_registry=None,
) -> CompiledStateGraph:
    if tool_registry is None:
        tool_registry = build_default_tool_registry(user_psyche.user_id)

    workflow = StateGraph(AgentState)

    # 1. 注册节点 (使用 partial 注入外部依赖)
    workflow.add_node("safety", safety_check_node)
    workflow.add_node("crisis_response", crisis_response_node)
    workflow.add_node(
        "thought_activation",
        partial(
            thought_activation_node,
            user_psyche=user_psyche,
            memory_store=memory_store,
        ),
    )
    workflow.add_node("research_resonance", research_resonance_node)
    workflow.add_node("reality_gate", reality_gate_node)
    workflow.add_node("background_fetch", background_fetch_node)
    workflow.add_node(
        "plan_investigation",
        partial(plan_investigation_node, tool_registry=tool_registry),
    )
    workflow.add_node(
        "validate_plan",
        partial(validate_plan_node, tool_registry=tool_registry),
    )
    workflow.add_node(
        "execute_plan",
        partial(execute_plan_node, tool_registry=tool_registry),
    )
    workflow.add_node("evaluate_evidence", evaluate_evidence_node)
    workflow.add_node("investigation_fallback", investigation_fallback_node)
    workflow.add_node("solve_with_evidence", solve_with_evidence_node)
    workflow.add_node("resonance", intent_resonance_node)
    workflow.add_node("routing", partial(route_skills_node, user_psyche=user_psyche))
    workflow.add_node(
        "execute_skills", partial(execute_skills_node, user_psyche=user_psyche)
    )
    workflow.add_node(
        "thought_cabinet",
        partial(
            thought_cabinet_node,
            user_psyche=user_psyche,
            thought_cabinet=thought_cabinet,
        ),
    )
    workflow.add_node("compose_plan", compose_plan_node)
    workflow.add_node("synthesis", partial(synthesis_node, user_psyche=user_psyche))

    # 2. 编排边 (Edges)
    workflow.set_entry_point("safety")

    workflow.add_conditional_edges(
        "safety",
        route_after_safety,
        {
            "crisis_response": "crisis_response",
            "thought_activation": "thought_activation",
        },
    )
    workflow.add_edge("crisis_response", END)
    workflow.add_edge("thought_activation", "research_resonance")
    workflow.add_edge("research_resonance", "reality_gate")
    workflow.add_conditional_edges(
        "reality_gate",
        route_after_reality_gate,
        {
            "investigative": "plan_investigation",
            "expressive": "background_fetch",
        },
    )
    workflow.add_edge("plan_investigation", "validate_plan")
    workflow.add_conditional_edges(
        "validate_plan",
        route_after_validation,
        {
            "execute_plan": "execute_plan",
            "plan_failed": "investigation_fallback",
        },
    )
    workflow.add_edge("execute_plan", "evaluate_evidence")
    workflow.add_conditional_edges(
        "evaluate_evidence",
        route_after_evidence,
        {
            "solve": "solve_with_evidence",
            "replan": "plan_investigation",
            "fallback": "investigation_fallback",
        },
    )
    workflow.add_edge("solve_with_evidence", "compose_plan")
    workflow.add_edge("investigation_fallback", "compose_plan")
    workflow.add_edge("background_fetch", "resonance")
    workflow.add_edge("resonance", "routing")
    workflow.add_edge("routing", "execute_skills")
    workflow.add_edge("execute_skills", "thought_cabinet")
    workflow.add_edge("thought_cabinet", "compose_plan")
    workflow.add_edge("compose_plan", "synthesis")
    workflow.add_edge("synthesis", END)

    return workflow.compile()
