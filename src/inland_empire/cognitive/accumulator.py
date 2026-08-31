"""Shared state-patch accumulation for cognitive pipeline implementations."""

from __future__ import annotations

from typing import Any

from inland_empire.cognitive.contracts import (
    ACCUMULATOR_FIELDS,
    CARRY_FORWARD_FIELDS,
    CognitiveRunResult,
    CognitiveState,
    StatePatch,
)
from inland_empire.observability.turn_trace import merge_turn_trace
from inland_empire.runtime.effects import EffectIntent


class CognitiveRunAccumulator:
    """Apply node patches with engine-independent merge semantics."""

    def __init__(self, initial_state: CognitiveState) -> None:
        self._state: CognitiveState = dict(initial_state)
        self._accumulated_fields: dict[str, Any] = {
            field: initial_state[field]
            for field in CARRY_FORWARD_FIELDS
            if field in initial_state
        }
        self._monologues: list[Any] = []
        self._effects: list[EffectIntent] = []
        self._response = ""
        self._evolution_thought_id: str | None = None
        self._active_skills: list[str] = []
        self._resonated_skill: str | None = None
        self._turn_trace: dict[str, Any] = dict(initial_state.get("turn_trace") or {})

    def record(self, node_name: str, patch: StatePatch | None) -> None:
        """Record one named node patch."""
        if not patch:
            return

        for field_name in CARRY_FORWARD_FIELDS:
            if field_name in patch:
                self._accumulated_fields[field_name] = patch[field_name]

        for field_name, value in patch.items():
            if field_name in ACCUMULATOR_FIELDS:
                existing = list(self._state.get(field_name) or [])
                existing.extend(list(value or []))
                self._state[field_name] = existing
            elif field_name == "turn_trace":
                self._turn_trace = merge_turn_trace(
                    self._turn_trace, dict(value or {})
                )
                self._state[field_name] = self._turn_trace
            else:
                self._state[field_name] = value

        if node_name == "routing" and patch.get("active_skills"):
            self._active_skills = list(patch.get("active_skills") or [])
        if node_name == "resonance":
            self._resonated_skill = patch.get("resonated_skill")
        if patch.get("internal_monologues"):
            self._monologues.extend(patch["internal_monologues"])
        if patch.get("effect_intents"):
            self._effects.extend(patch["effect_intents"])
        if "response" in patch:
            self._response = str(patch["response"] or "")
        if "evolution_thought_id" in patch:
            self._evolution_thought_id = patch["evolution_thought_id"]

    def current_state(self) -> CognitiveState:
        """Return an isolated state copy for the next framework-neutral node."""
        return dict(self._state)

    def finish(self) -> CognitiveRunResult:
        """Return an isolated result snapshot."""
        return CognitiveRunResult(
            state=dict(self._state),
            accumulated_fields=dict(self._accumulated_fields),
            monologues=list(self._monologues),
            effects=list(self._effects),
            response=self._response,
            evolution_thought_id=self._evolution_thought_id,
            active_skills=list(self._active_skills),
            resonated_skill=self._resonated_skill,
            turn_trace=dict(self._turn_trace),
        )
