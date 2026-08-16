import operator
from typing import Annotated, Any, TypedDict

from inland_empire.schemas.state import CONSTRUCTOR_ONLY_FIELDS, InitialAgentState

# Fields that nodes set once and later nodes must not lose. This is the single
# source of truth for agent.py's carry-forward loop (docs/product_direction.md
# §7.5). Every field here must exist in InitialAgentState (pydantic — the single
# source for plain fields) and therefore in the derived AgentState TypedDict;
# validate_carry_forward_schema_parity() guards it.
CARRY_FORWARD_FIELDS: frozenset[str] = frozenset({
    "thought_activation_event",
    "thought_research_resonance_event",
    "background_context",
    "needs_background",
    "background_types",
    "factuality_mode",
    "time_sensitivity",
    "response_mode",
    "direct_answer_required",
    "disable_lore_context",
    "question_signals",
    "compose_plan",
    "detected_entities",
    "safety_triggered",
    "safety_severity",
    "safety_style_mode",
    "safety_confidence",
    "safety_rationale",
    "safety_signals",
    "safety_short_circuit",
    "safety_override",
})


class InternalMonologue(TypedDict):
    skill_name: str
    attribute: str
    dice_roll: str
    passed: bool
    content: str
    intent: str
    original_lore: str
    role: str
    relation: str
    priority: int
    confidence: float
    world_claim: str
    judgment: str
    reasons: list[str]
    uncertainty: str
    voice_line: str
    emotional_function: str


# Reducer channels (Annotated[list, operator.add]) are graph-only: the pydantic
# `InitialAgentState` describes the validated constructor, not the accumulated
# runtime channels, so these live here next to the graph schema.
GRAPH_ACCUMULATOR_FIELDS: dict[str, Any] = {
    "messages": Annotated[list, operator.add],
    "skill_outputs": Annotated[list, operator.add],
    "internal_monologues": Annotated[list, operator.add],
    # EffectIntents emitted by nodes; accumulated so every node's effects reach
    # ObservationResult (declared here — undeclared keys are dropped by the
    # StateGraph schema, which silently broke effect delivery before).
    "effect_intents": Annotated[list, operator.add],
}


def _graph_state_annotations() -> dict[str, Any]:
    """Derive the LangGraph TypedDict from the pydantic single source.

    Every plain field has one home: `InitialAgentState.model_fields`.
    `CONSTRUCTOR_ONLY_FIELDS` are validated at construction but never enter the
    graph state; the accumulator channels above are graph-only. Adding a field
    to the pydantic model automatically adds it to the graph schema — the two
    can no longer drift.
    """
    annotations: dict[str, Any] = {}
    for name, field_info in InitialAgentState.model_fields.items():
        if name in CONSTRUCTOR_ONLY_FIELDS:
            continue
        annotations[name] = field_info.annotation
    annotations.update(GRAPH_ACCUMULATOR_FIELDS)
    return annotations


AgentState = TypedDict("AgentState", _graph_state_annotations())
