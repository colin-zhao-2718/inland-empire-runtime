"""
AgentRuntime — orchestration seam (docs/product_direction.md §7.3).

Adapters call `AgentRuntime.observe(persona_id, content, save_policy)` instead
of reaching into the graph or the session cache: it resolves the cached
session, hydrates per-turn context on EVERY observe (chat history, memory
context, last-turn intents, pending internalization events), runs
`AgentSession.observe()`, and under an explicit save policy persists the full
turn (messages, psyche snapshot, skill usage, memory pipeline), applies
effects, acknowledges surfaced events, and invalidates the cached session so
the next access re-hydrates from storage.

Reading context is independent of persistence: `ephemeral` forbids writes and
event consumption, never writes — "remembers by default" holds for both
policies.

`AgentSession.observe()` remains the effect-producing engine boundary: it
never executes durable persistence writes itself.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Literal

from inland_empire import config
from inland_empire.agent import AgentSession, ObservationResult
from inland_empire.logic.response_mode import analyze_response_mode
from inland_empire.managers.agent_manager import SessionNotFoundError
from inland_empire.memory_runtime import DefaultMemoryRuntime, MemoryRuntime
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.effects import RuntimeStoreEffectApplier

logger = logging.getLogger(__name__)

SavePolicy = Literal["ephemeral", "save"]

class AgentRuntime:
    def __init__(
        self,
        agent_manager: Any | None = None,
        memory_runtime: MemoryRuntime | None = None,
    ) -> None:
        if agent_manager is None:
            # default to the process-wide session manager singleton so cached
            # sessions (and the Chroma store) are shared across adapters
            from inland_empire.managers.agent_manager import (
                agent_manager as default_manager,
            )

            agent_manager = default_manager
        self._agent_manager = agent_manager
        self._memory_runtime = memory_runtime or DefaultMemoryRuntime()

    @property
    def agent_manager(self) -> Any:
        return self._agent_manager

    async def observe(
        self,
        persona_id: str,
        content: str,
        *,
        save_policy: SavePolicy = "ephemeral",
        source: dict[str, Any] | None = None,
    ) -> ObservationResult:
        """Run one turn through the engine.

        save_policy="save": the full turn is persisted (messages, psyche
        snapshot, skill usage, memory pipeline), effects are applied, surfaced
        internalization events are acknowledged, and the cached session is
        invalidated.
        save_policy="ephemeral": no durable writes and no event consumption —
        but context is still hydrated (reads are always allowed). An
        uninitialized persona falls back to a transient session.
        """
        if save_policy not in {"ephemeral", "save"}:
            raise ValueError(
                f"Unsupported save_policy={save_policy!r}; expected "
                "'ephemeral' or 'save'"
            )

        try:
            session: AgentSession = self._agent_manager.get_session(persona_id)
        except SessionNotFoundError:
            if save_policy != "ephemeral":
                raise
            session = self._agent_manager.build_ephemeral_session(persona_id)
        canonical_id = session.persona_id

        # One analysis and one immutable pre-turn recall snapshot are shared
        # by memory selection and cognitive execution.
        response_analysis = analyze_response_mode(content)
        snapshot = self._memory_runtime.prepare_turn(
            canonical_id,
            content,
            source=source or {},
            now=datetime.now(timezone.utc),
            response_analysis=response_analysis,
        )
        surfaced_events = snapshot.pending_event_dicts()
        turn_source = snapshot.situation.as_source_dict()

        # -- engine turn --------------------------------------------------
        result = await session.observe(
            content,
            chat_history=snapshot.chat_history_dicts(),
            user_memory_context=snapshot.memory_context_dict(),
            last_turn_intents=snapshot.last_turn_intent_dicts(),
            internalization_events=surfaced_events,
            source=turn_source,
            response_analysis=response_analysis,
        )
        recall_trace = snapshot.recall_trace.as_dict()
        # Phase 1 alias remains during migration; Phase 2 canonicalizes all
        # pre-turn and dynamic recall under the nested memory namespace.
        result.turn_trace["memory_recall"] = recall_trace
        result.turn_trace.setdefault("memory", {})["pre_turn"] = recall_trace
        if surfaced_events:
            result.internalization_events = surfaced_events

        # -- save policy ---------------------------------------------------
        if save_policy == "save":
            self._persist_turn(
                canonical_id,
                content,
                result,
                turn_source,
                surfaced_events,
                acknowledge_events=not bool(result.safety.get("triggered")),
            )
            # Cache invalidation v1: the next get_session() re-hydrates from
            # storage, so effect-written progress/state are never stale.
            self._agent_manager.clear_session(persona_id)

        return result

    def _persist_turn(
        self,
        canonical_id: str,
        content: str,
        result: ObservationResult,
        source: dict[str, Any] | None,
        surfaced_events: list[dict[str, Any]],
        acknowledge_events: bool = True,
    ) -> None:
        """Persist the complete turn. Mirrors the CLI's save path so adapters
        migrating from `_persist_observation` lose nothing: messages (with the
        caller's source), psyche snapshot, skill usage, memory pipeline,
        effects, and only then event acknowledgment."""
        # Preserve the caller's full source metadata (platform, author, …),
        # defaulting the legacy "source" key to the platform or "runtime".
        source_meta = dict(source or {})
        source_meta.setdefault("source", source_meta.pop("platform", "runtime"))
        env_context = source_meta
        durable_turn = database.save_turn_with_memory_job(
            canonical_id,
            content,
            result.response,
            assistant_monologues=result.monologues,
            env_context=env_context,
            max_attempts=config.memory_maintenance_max_attempts(),
        )
        user_msg_id = int(durable_turn["user_message_id"])
        assistant_msg_id = int(durable_turn["assistant_message_id"])

        # Single-writer rule: the snapshot may sync definitions/narrative but
        # never overwrites existing progress/state (handled inside the store).
        database.update_user_thoughts(
            canonical_id, result.user_psyche_snapshot.get("thoughts", [])
        )
        database.increment_skill_usage(
            canonical_id,
            active_skills=result.active_skills,
            resonated_skill=result.resonated_skill,
        )
        # Refresh the snapshot so the returned result reflects the counters
        # persisted this turn (real skill_stats, docs/product_direction.md §7.4).
        result.user_psyche_snapshot["skill_stats"] = database.list_user_skill_stats(
            canonical_id
        )

        RuntimeStoreEffectApplier(canonical_id).apply(result.effects)

        if user_msg_id:
            outcome = self._memory_runtime.process_persisted_turn(
                canonical_id,
                user_msg_id,
                assistant_msg_id,
                source=env_context,
            )
            result.turn_trace.setdefault("memory", {})["maintenance"] = {
                "ok": outcome.ok,
                "duration_ms": outcome.duration_ms,
                "candidate_counts": outcome.candidate_counts or {},
                "error_code": outcome.error_code,
            }
            if not outcome.ok:
                logger.warning(
                    "Memory pipeline degraded for user_id=%s message_id=%s "
                    "code=%s error_type=%s",
                    canonical_id,
                    user_msg_id,
                    outcome.error_code,
                    outcome.error_type,
                )

        # Acknowledge surfaced events only after the whole turn is durable AND
        # they were surfaced through the normal voice/synthesis path. A safety
        # short-circuit bypasses the prompts, so the events stay pending for the
        # next normal turn (docs/product_direction.md §7.2).
        if surfaced_events and acknowledge_events:
            database.acknowledge_internalization_events(
                canonical_id,
                [event["event_id"] for event in surfaced_events],
            )
