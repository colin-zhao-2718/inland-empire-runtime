"""
Inland Empire Agent — LangGraph StateGraph (Disco Elysium Architecture)
Orchestration Manifest
"""

import logging
from functools import partial

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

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
from inland_empire.tools import (
    ConversationRecallTool,
    RetrieveMemoryTool,
    ToolRegistry,
    WebSearchTool,
)

logger = logging.getLogger(__name__)


def build_graph(
    user_psyche: UserPsyche,
    memory_store,
    thought_cabinet,
    tool_registry=None,
) -> CompiledStateGraph:
    if tool_registry is None:
        tool_registry = ToolRegistry()
        tool_registry.register(WebSearchTool())
        tool_registry.register(RetrieveMemoryTool(user_id=user_psyche.user_id))
        tool_registry.register(ConversationRecallTool(user_id=user_psyche.user_id))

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
        _route_after_safety,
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
        _route_after_reality_gate,
        {
            "investigative": "plan_investigation",
            "expressive": "background_fetch",
        },
    )
    workflow.add_edge("plan_investigation", "validate_plan")
    workflow.add_conditional_edges(
        "validate_plan",
        _route_after_validation,
        {
            "execute_plan": "execute_plan",
            "plan_failed": "investigation_fallback",
        },
    )
    workflow.add_edge("execute_plan", "evaluate_evidence")
    workflow.add_conditional_edges(
        "evaluate_evidence",
        _route_after_evidence,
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


def _route_after_safety(state: AgentState) -> str:
    if state.get("safety_short_circuit"):
        return "crisis_response"
    return "thought_activation"


def _route_after_reality_gate(state: AgentState) -> str:
    needs_background = bool(state.get("needs_background"))
    factuality_mode = state.get("factuality_mode", "none")
    time_sensitivity = state.get("time_sensitivity", "low")
    if needs_background and factuality_mode == "strict" and time_sensitivity == "high":
        return "investigative"
    return "expressive"


def _route_after_validation(state: AgentState) -> str:
    if state.get("plan_valid"):
        return "execute_plan"
    return "plan_failed"


def _route_after_evidence(state: AgentState) -> str:
    if state.get("needs_replan") and state.get("replans_used", 0) <= state.get(
        "max_replans", 1
    ):
        return "replan"
    if state.get("evidence_sufficient"):
        return "solve"
    return "fallback"
