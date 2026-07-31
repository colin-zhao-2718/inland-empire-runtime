from inland_empire.core.safety import (
    build_legacy_compatible_crisis_override,
    run_safety_triage,
)
from inland_empire.core.state import AgentState


def safety_check_node(state: AgentState) -> dict:
    triage = run_safety_triage(state["message"])
    safety_triggered = triage.should_short_circuit or triage.severity == "critical"
    return {
        "safety_triggered": safety_triggered,
        "safety_severity": triage.severity,
        "safety_override": build_legacy_compatible_crisis_override(
            message=state["message"],
            triage=triage,
        ),
        "safety_confidence": triage.confidence,
        "safety_rationale": triage.rationale,
        "safety_signals": triage.signals,
        "safety_style_mode": triage.style_mode,
        "safety_allow_skill_chorus": triage.allow_skill_chorus,
        "safety_needs_support_resources": triage.needs_support_resources,
        "safety_short_circuit": triage.should_short_circuit,
        "safety_min_response_requirements": triage.min_response_requirements,
    }


def crisis_response_node(state: AgentState) -> dict:
    response = state.get("safety_override") or ""
    if not response:
        triage = run_safety_triage(state["message"])
        response = build_legacy_compatible_crisis_override(
            message=state["message"],
            triage=triage,
        )

    return {
        "response": response,
        "internal_monologues": [],
        "evolution_thought_id": None,
    }
