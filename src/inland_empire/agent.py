"""
Inland Empire — Agent Session

A single agent persona backed by a LangGraph cognitive pipeline.
``AgentSession.observe()`` is the core operation: it runs the full
cognitive pipeline (safety → thought activation → reality gate →
resonance → routing → skill execution → thought cabinet →
compose → synthesis) on external content and returns a structured
``ObservationResult``.

The agent does zero I/O inside ``observe()``. Callers (CLI adapter,
future MCP adapter) are responsible for loading chat
history, memory context, and last-turn intents from storage, and for
deciding what to persist afterward.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph

from inland_empire.core.graph import build_graph
from inland_empire.core.output_contract import (
    normalize_voice_relation,
    voice_priority,
)
from inland_empire.core.psyche_model import UserPsyche, user_skill_stats_to_dict
from inland_empire.core.state import CARRY_FORWARD_FIELDS
from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.llm.providers import chat as llm_provider
from inland_empire.logic.response_mode import analyze_response_mode
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.observability.trace_logging import get_request_id
from inland_empire.observability.turn_metrics import reset_metrics
from inland_empire.observability.turn_trace import (
    build_turn_trace_base,
    merge_turn_trace,
)
from inland_empire.persistence.runtime_store import (
    runtime_backend_name,
    vector_backend_name,
)
from inland_empire.runtime.effects import EffectIntent
from inland_empire.schemas.state import build_initial_agent_state

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ObservationResult
# ---------------------------------------------------------------------------


@dataclass
class ObservationResult:
    """Structured output from a single cognitive turn.

    Everything the caller needs to format output, persist side effects,
    or inspect what happened inside the pipeline.
    """

    content: str
    safety: dict[str, Any]
    thought_activation: dict[str, Any] | None
    response_mode: str
    needs_background: bool
    background_context: dict[str, Any]
    active_skills: list[str]
    resonated_skill: str | None
    monologues: list[dict[str, Any]]
    response: str
    detected_entities: list[str]
    evolution_thought_id: str | None
    compose_plan: dict[str, Any]
    turn_trace: dict[str, Any]

    # Snapshot of mutable psyche state *after* this turn so callers can
    # persist thoughts, attributes, and skill stats if they choose to.
    user_psyche_snapshot: dict[str, Any] = field(default_factory=dict)
    effects: list[EffectIntent] = field(default_factory=list)

    # Pending internalization events hydrated at turn start
    # (docs/product_direction.md §7.2). Surfaced here so adapters can display
    # them; they are acknowledged only when the turn is persisted.
    internalization_events: list[dict[str, Any]] = field(default_factory=list)

    # Turn-scoped research resonance event (which researching thought matched
    # and its progress before the advance).
    thought_research_resonance_event: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# AgentSession
# ---------------------------------------------------------------------------


class AgentSession:
    """A single agent persona with a compiled cognitive graph.

    The session holds in-memory state (psyche, thought cabinet, skill
    stats) that mutates across calls to ``observe()``.  Persistence is
    the caller's responsibility — inspect ``ObservationResult`` and
    decide what to write.

    Typically constructed by ``AgentManager`` (which bootstraps from
    storage) or directly by the CLI for ephemeral one-shot use.
    """

    def __init__(
        self,
        persona_id: str,
        user_psyche: UserPsyche,
        memory_store: Any,  # ChromaMemoryStore
        thought_cabinet: ThoughtCabinet,
        tool_registry: Any | None = None,
    ):
        self.persona_id = persona_id
        self.user_psyche = user_psyche
        self.memory_store = memory_store
        self.thought_cabinet = thought_cabinet
        self.agent_graph: CompiledStateGraph = build_graph(
            user_psyche=self.user_psyche,
            memory_store=self.memory_store,
            thought_cabinet=self.thought_cabinet,
            tool_registry=tool_registry,
        )

    # ------------------------------------------------------------------
    # observe()
    # ------------------------------------------------------------------

    async def observe(
        self,
        content: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        user_memory_context: dict[str, Any] | None = None,
        last_turn_intents: list[dict[str, str]] | None = None,
        internalization_events: list[dict[str, Any]] | None = None,
        source: dict[str, Any] | None = None,
    ) -> ObservationResult:
        """Run the full cognitive pipeline on *content*.

        Parameters
        ----------
        content:
            The text to process (a social-media post, article excerpt,
            user message, …).
        chat_history:
            Recent conversation context as ``[{"role":..., "content":...}]``.
            Optional — pass ``None`` or an empty list for one-shot use.
        user_memory_context:
            Pre-built memory context from ``build_user_memory_context()``.
            Optional — pass ``None`` or an empty dict for one-shot use.
        last_turn_intents:
            Skill intents from the previous assistant turn, used by the
            resonance node.  Optional.
        source:
            Arbitrary metadata about the source (platform, author, url,
            …).  Attached to the turn trace.

        Returns
        -------
        ObservationResult
            Structured result including monologues, synthesis response,
            safety assessment, thought activation event, and a snapshot
            of the mutated psyche state.
        """
        # -- build initial agent state ---------------------------------
        chat_history = list(chat_history or [])
        memory_context = dict(user_memory_context or {})
        last_intents = list(last_turn_intents or [])

        response_analysis = analyze_response_mode(content)
        initial_state: dict[str, Any] = build_initial_agent_state(
            message=content,
            chat_history=chat_history,
            user_id=self.persona_id,
            env_context=source or {},
            response_analysis=response_analysis,
            user_memory_context=memory_context,
            last_turn_intents=last_intents,
            internalization_events=internalization_events,
        )
        request_id = get_request_id()
        turn_id = request_id if request_id and request_id != "-" else uuid4().hex
        turn_metrics = reset_metrics()
        initial_state["turn_id"] = turn_id
        initial_state["turn_trace"] = build_turn_trace_base(
            provider={
                "name": llm_provider.provider_name(),
                "label": llm_provider.provider_label(),
                "fast_chat_model": llm_provider.fast_chat_model(),
                "heavy_chat_model": llm_provider.heavy_chat_model(),
                "embedding_model": llm_provider.embedding_model(),
            },
            embedding=embedding_fingerprint(),
            storage={
                "runtime_backend": runtime_backend_name(),
                "vector_backend": vector_backend_name(),
            },
        )
        initial_state["turn_trace"]["turn_id"] = turn_id
        initial_state["turn_trace"]["memory"] = {
            "profile_slot_count": len(memory_context.get("profile_slots") or []),
            "memory_entry_count": len(memory_context.get("memory_entries") or []),
        }

        # -- run the graph ----------------------------------------------
        all_monologues: list[Any] = []
        all_effect_intents: list[EffectIntent] = []
        final_response_text = ""
        evolution_thought_id: str | None = None
        active_skills: list[str] = []
        resonated_skill: str | None = None
        # Fields set by specific nodes that we need to carry forward
        # even when later nodes don't echo them. Single source of truth:
        # core.state.CARRY_FORWARD_FIELDS (docs/product_direction.md §7.5).
        _carry_forward_fields = CARRY_FORWARD_FIELDS

        # Seed accumulated fields from initial_state so that safety
        # short-circuit / crisis paths (which skip most nodes) still
        # carry the response analysis values that started the graph.
        accumulated_fields: dict[str, Any] = {
            field: initial_state[field]
            for field in _carry_forward_fields
            if field in initial_state
        }
        turn_trace: dict[str, Any] = dict(initial_state.get("turn_trace") or {})

        async for output in self.agent_graph.astream(initial_state):
            for node_name, node_data in output.items():
                if not node_data:
                    continue

                # Accumulate carry-forward fields from every node.
                for field_name in _carry_forward_fields:
                    if field_name in node_data:
                        accumulated_fields[field_name] = node_data[field_name]

                if node_name == "routing" and node_data.get("active_skills"):
                    active_skills = list(node_data.get("active_skills") or [])
                if node_name == "resonance":
                    resonated_skill = node_data.get("resonated_skill")
                if node_data.get("internal_monologues"):
                    all_monologues.extend(node_data["internal_monologues"])
                if node_data.get("effect_intents"):
                    all_effect_intents.extend(node_data["effect_intents"])
                if "response" in node_data:
                    final_response_text = node_data["response"]
                if "evolution_thought_id" in node_data:
                    evolution_thought_id = node_data["evolution_thought_id"]
                if node_data.get("turn_trace"):
                    turn_trace = merge_turn_trace(turn_trace, node_data["turn_trace"])

        # -- collect fields from accumulated state ----------------------
        turn_metrics.finish()
        turn_trace["metrics"] = turn_metrics.snapshot()
        safety = {
            "triggered": bool(accumulated_fields.get("safety_triggered")),
            "severity": str(accumulated_fields.get("safety_severity") or "none"),
            "style_mode": str(accumulated_fields.get("safety_style_mode") or "normal"),
            "confidence": float(accumulated_fields.get("safety_confidence") or 0.0),
            "rationale": str(accumulated_fields.get("safety_rationale") or ""),
            "signals": list(accumulated_fields.get("safety_signals") or []),
        }

        # -- build psyche snapshot for caller persistence ---------------
        psyche_snapshot = self._build_psyche_snapshot()
        turn_trace["effects"] = [effect.kind for effect in all_effect_intents]

        # -- assemble result from accumulated fields --------------------
        return ObservationResult(
            content=content,
            safety=safety,
            thought_activation=accumulated_fields.get("thought_activation_event"),
            thought_research_resonance_event=accumulated_fields.get(
                "thought_research_resonance_event"
            ),
            response_mode=str(accumulated_fields.get("response_mode") or "dramatic"),
            needs_background=bool(accumulated_fields.get("needs_background")),
            background_context=dict(accumulated_fields.get("background_context") or {}),
            active_skills=active_skills,
            resonated_skill=resonated_skill,
            monologues=_monologues_as_dicts(all_monologues),
            response=final_response_text,
            detected_entities=list(accumulated_fields.get("detected_entities") or []),
            evolution_thought_id=evolution_thought_id,
            compose_plan=dict(accumulated_fields.get("compose_plan") or {}),
            turn_trace=turn_trace,
            user_psyche_snapshot=psyche_snapshot,
            effects=all_effect_intents,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_psyche_snapshot(self) -> dict[str, Any]:
        """Capture current mutable psyche state for the caller to persist."""
        return {
            "thoughts": [t.model_dump() for t in self.user_psyche.thoughts],
            "attributes": self.user_psyche.base_attributes.model_dump(),
            "skill_stats": {
                name: user_skill_stats_to_dict(stat)
                for name in _skill_names_from_psyche(self.user_psyche)
                if (stat := _find_skill_stat(self.user_psyche, name)) is not None
            },
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _monologues_as_dicts(monologues: list[Any]) -> list[dict[str, Any]]:
    """Normalise monologue objects to dicts and guarantee GUI protocol fields."""
    result: list[dict[str, Any]] = []
    for index, m in enumerate(monologues):
        if hasattr(m, "model_dump"):
            item = m.model_dump()
        elif isinstance(m, dict):
            item = dict(m)
        else:
            item = {"content": str(m)}
        item["relation"] = normalize_voice_relation(item.get("relation"))
        item["priority"] = voice_priority(item.get("priority"), fallback=index + 1)
        result.append(item)
    return result


def _find_skill_stat(psyche: UserPsyche, skill_name: str) -> Any:
    """Return the UserSkillStats for *skill_name* or None."""
    return getattr(psyche, "skill_stats", {}).get(skill_name)


def _skill_names_from_psyche(psyche: UserPsyche) -> list[str]:
    """Return skill names currently tracked in the psyche (states + stats)."""
    return sorted(
        set(getattr(psyche, "skills", {}).keys())
        | set(getattr(psyche, "skill_stats", {}).keys())
    )
