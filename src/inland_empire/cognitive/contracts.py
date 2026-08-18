"""Contracts shared by every cognitive pipeline implementation.

No type in this module depends on LangGraph.  The current LangGraph adapter and
the future plain-Python pipeline both return ``CognitiveRunResult`` so
``AgentSession`` can preserve its stable ``ObservationResult`` boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias, runtime_checkable

from inland_empire.runtime.effects import EffectIntent

CognitiveState: TypeAlias = dict[str, Any]
StatePatch: TypeAlias = dict[str, Any]

# Fields emitted once by a node and consumed after later nodes have run.  This
# belongs to the engine contract, not to any one graph framework.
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

# List fields whose patches append rather than replace.  LangGraph maps these
# names to reducer channels; the plain engine will use the same merge rule.
ACCUMULATOR_FIELDS: frozenset[str] = frozenset({
    "messages",
    "skill_outputs",
    "internal_monologues",
    "effect_intents",
})


@dataclass
class CognitiveRunResult:
    """Framework-neutral result of one complete cognitive pipeline run."""

    state: CognitiveState
    accumulated_fields: dict[str, Any]
    monologues: list[Any] = field(default_factory=list)
    effects: list[EffectIntent] = field(default_factory=list)
    response: str = ""
    evolution_thought_id: str | None = None
    active_skills: list[str] = field(default_factory=list)
    resonated_skill: str | None = None
    turn_trace: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CognitivePipeline(Protocol):
    """Execution seam implemented by LangGraph and future plain pipelines."""

    @property
    def name(self) -> str:
        """Stable implementation identifier for traces and status output."""
        ...

    async def run(self, initial_state: CognitiveState) -> CognitiveRunResult:
        """Execute one complete turn without durable persistence writes."""
        ...
