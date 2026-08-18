from typing import Any

from pydantic import BaseModel, Field

from inland_empire.schemas.response_analysis import ResponseAnalysis


class ChatHistoryEntry(BaseModel):
    role: str
    content: str


class BackgroundContext(BaseModel):
    summary: str = ""
    risk_level: str = "none"
    factual_claims: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)


class TurnIntent(BaseModel):
    skill: str
    intent: str


class InitialAgentState(BaseModel):
    """Single source of truth for plain graph-state fields.

    `core/state.py` derives the LangGraph `AgentState` TypedDict from this
    model's `model_fields` (plus its own graph-only accumulator channels), so
    the two schemas cannot drift. Fields listed in `CONSTRUCTOR_ONLY_FIELDS`
    are validated here but never enter the graph state.
    """

    turn_id: str = ""
    message: str
    chat_history: list[ChatHistoryEntry] = Field(default_factory=list)
    user_id: str
    pending_internalization_events: list[dict[str, Any]] = Field(default_factory=list)
    # Constructor-only fields (below, `persona`) are validated at construction
    # but never enter the LangGraph state — see CONSTRUCTOR_ONLY_FIELDS.
    history: list[Any] = Field(default_factory=list)
    agent_mode: str = "idle"
    env_context: dict[str, Any] = Field(default_factory=dict)
    persona: str = "architect"
    safety_triggered: bool = False
    safety_severity: str = "none"
    safety_override: str = ""
    safety_confidence: float = 0.0
    safety_rationale: str = ""
    safety_signals: list[str] = Field(default_factory=list)
    safety_style_mode: str = "normal"
    safety_allow_skill_chorus: bool = True
    safety_needs_support_resources: bool = False
    safety_short_circuit: bool = False
    safety_min_response_requirements: list[str] = Field(default_factory=list)
    recalled_memories: list[dict[str, Any]] = Field(default_factory=list)
    user_memory_context: dict[str, Any] = Field(default_factory=dict)
    profile_slots: list[dict[str, Any]] = Field(default_factory=list)
    memory_entries: list[dict[str, Any]] = Field(default_factory=list)
    graph_summary: str = ""
    needs_background: bool = False
    background_types: list[str] = Field(default_factory=list)
    factuality_mode: str = "none"
    time_sensitivity: str = "low"
    background_context: BackgroundContext = Field(default_factory=BackgroundContext)
    recommended_anchor_skills: list[str] = Field(default_factory=list)
    suggested_chorus_skills: list[str] = Field(default_factory=list)
    anchor_skills: list[str] = Field(default_factory=list)
    chorus_skills: list[str] = Field(default_factory=list)
    active_skills: list[str] = Field(default_factory=list)
    skill_outputs: list[Any] = Field(default_factory=list)
    internal_monologues: list[Any] = Field(default_factory=list)
    thought_activation_event: dict[str, Any] | None = None
    thought_research_resonance_event: dict[str, Any] | None = None
    compose_plan: dict[str, Any] = Field(default_factory=dict)
    response: str = ""
    detected_entities: list[str] = Field(default_factory=list)
    last_turn_intents: list[TurnIntent] = Field(default_factory=list)
    resonated_skill: str | None = None
    forced_volition: bool = False
    response_mode: str
    direct_answer_required: bool
    disable_lore_context: bool
    question_signals: list[str] = Field(default_factory=list)
    evolution_thought_id: str | None = None
    turn_trace: dict[str, Any] = Field(default_factory=dict)
    investigation_plan: dict[str, Any] | None = None
    plan_valid: bool = False
    plan_error: str | None = None
    plan_validation_error: str | None = None
    tool_results: list[Any] = Field(default_factory=list)
    all_evidence: list[Any] = Field(default_factory=list)
    evidence_sufficient: bool = False
    evidence_summary: str = ""
    needs_replan: bool = False
    replan_reason: str | None = None
    replans_used: int = 0
    max_replans: int = 1
    execution_error: str | None = None
    investigation_response: str = ""


# Pydantic fields that are validated at construction but never enter the
# LangGraph state. `core/state.py` skips these when deriving AgentState.
CONSTRUCTOR_ONLY_FIELDS: frozenset[str] = frozenset({"history", "persona"})


def build_initial_agent_state(
    *,
    message: str,
    chat_history: list[dict[str, str]],
    user_id: str,
    env_context: dict[str, Any] | None,
    response_analysis: ResponseAnalysis,
    user_memory_context: dict[str, Any] | None,
    last_turn_intents: list[dict[str, str]],
    internalization_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    memory_context = dict(user_memory_context or {})
    state = InitialAgentState(
        message=message,
        chat_history=[ChatHistoryEntry.model_validate(item) for item in chat_history],
        user_id=user_id,
        env_context=env_context or {},
        user_memory_context=memory_context,
        profile_slots=list(memory_context.get("profile_slots") or []),
        memory_entries=list(memory_context.get("memory_entries") or []),
        needs_background=response_analysis.needs_background,
        background_types=response_analysis.background_types,
        factuality_mode=response_analysis.factuality_mode,
        time_sensitivity=response_analysis.time_sensitivity,
        recommended_anchor_skills=response_analysis.preferred_skills,
        suggested_chorus_skills=response_analysis.preferred_chorus_skills,
        response_mode=response_analysis.response_mode,
        direct_answer_required=response_analysis.direct_answer_required,
        disable_lore_context=response_analysis.disable_lore_context,
        question_signals=response_analysis.question_signals,
        last_turn_intents=[
            TurnIntent.model_validate(item) for item in last_turn_intents
        ],
        pending_internalization_events=list(internalization_events or []),
    )
    return state.model_dump()



def validate_carry_forward_schema_parity() -> list[str]:
    """Return CARRY_FORWARD_FIELDS missing from either state schema.

    Empty list means parity; non-empty lists the exact fields that would be
    silently dropped by LangGraph or never seeded by InitialAgentState
    (docs/product_direction.md §7.5). AgentState is derived from
    InitialAgentState, so this is a redundant runtime guard against deleting a
    carry field from the pydantic single source.
    """
    from inland_empire.cognitive.contracts import CARRY_FORWARD_FIELDS
    from inland_empire.core.state import AgentState

    model_fields = set(InitialAgentState.model_fields)
    typed_fields = set(AgentState.__annotations__)
    return sorted(
        (CARRY_FORWARD_FIELDS - model_fields) | (CARRY_FORWARD_FIELDS - typed_fields)
    )
