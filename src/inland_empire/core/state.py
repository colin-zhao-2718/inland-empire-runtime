import operator
from typing import Annotated, Any, TypedDict


# Fields that nodes set once and later nodes must not lose. This is the single
# source of truth for agent.py's carry-forward loop (docs/product_direction.md
# §7.5): every field here must be declared in both AgentState (TypedDict) and
# InitialAgentState (pydantic), enforced by validate_carry_forward_schema_parity.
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
    confidence: float
    world_claim: str
    judgment: str
    reasons: list[str]
    uncertainty: str
    voice_line: str
    emotional_function: str


class AgentState(TypedDict):
    turn_id: str
    messages: Annotated[list, operator.add]
    message: str
    chat_history: list[dict[str, str]]
    user_id: str
    pending_internalization_events: list[dict[str, Any]]
    agent_mode: str
    env_context: dict[str, Any]
    safety_triggered: bool
    safety_severity: str
    safety_override: str
    safety_confidence: float
    safety_rationale: str
    safety_signals: list[str]
    safety_style_mode: str
    safety_allow_skill_chorus: bool
    safety_needs_support_resources: bool
    safety_short_circuit: bool
    safety_min_response_requirements: list[str]
    recalled_memories: list[dict[str, Any]]
    user_memory_context: dict[str, Any]
    profile_slots: list[dict[str, Any]]
    memory_entries: list[dict[str, Any]]
    graph_summary: str
    needs_background: bool
    background_types: list[str]
    factuality_mode: str
    time_sensitivity: str
    background_context: dict[str, Any]
    recommended_anchor_skills: list[str]
    suggested_chorus_skills: list[str]
    anchor_skills: list[str]
    chorus_skills: list[str]
    active_skills: list[str]
    skill_outputs: Annotated[list, operator.add]
    internal_monologues: Annotated[list, operator.add]
    # EffectIntents emitted by nodes; accumulated so every node's effects reach
    # ObservationResult (declared here — undeclared keys are dropped by the
    # StateGraph schema, which silently broke effect delivery before).
    effect_intents: Annotated[list, operator.add]
    thought_activation_event: dict[str, Any] | None
    thought_research_resonance_event: dict[str, Any] | None
    compose_plan: dict[str, Any]
    response: str
    detected_entities: list[str]
    last_turn_intents: list[dict]
    resonated_skill: str | None
    forced_volition: bool
    response_mode: str
    direct_answer_required: bool
    disable_lore_context: bool
    question_signals: list[str]
    evolution_thought_id: str | None
    turn_trace: dict[str, Any]
    investigation_plan: dict[str, Any] | None
    plan_valid: bool
    plan_error: str | None
    plan_validation_error: str | None
    tool_results: list[dict[str, Any]]
    all_evidence: list[dict[str, Any]]
    evidence_sufficient: bool
    evidence_summary: str
    needs_replan: bool
    replan_reason: str | None
    replans_used: int
    max_replans: int
    execution_error: str | None
    investigation_response: str
