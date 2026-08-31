"""Framework-neutral cognitive control-flow decisions."""

from __future__ import annotations

from inland_empire.cognitive.contracts import CognitiveState


def route_after_safety(state: CognitiveState) -> str:
    return "crisis_response" if state.get("safety_short_circuit") else "thought_activation"


def route_after_reality_gate(state: CognitiveState) -> str:
    if (
        bool(state.get("needs_background"))
        and state.get("factuality_mode", "none") == "strict"
        and state.get("time_sensitivity", "low") == "high"
    ):
        return "investigative"
    return "expressive"


def route_after_validation(state: CognitiveState) -> str:
    return "execute_plan" if state.get("plan_valid") else "plan_failed"


def route_after_evidence(state: CognitiveState) -> str:
    if state.get("needs_replan") and state.get("replans_used", 0) <= state.get(
        "max_replans", 1
    ):
        return "replan"
    return "solve" if state.get("evidence_sufficient") else "fallback"
