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

from inland_empire.agent import AgentSession, ObservationResult
from inland_empire.managers.agent_manager import SessionNotFoundError
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.effects import RuntimeStoreEffectApplier

logger = logging.getLogger(__name__)

SavePolicy = Literal["ephemeral", "save"]

HISTORY_LIMIT = 8

# Only this many pending internalization events are surfaced into one turn;
# the rest stay pending for later turns (docs/product_direction.md §7.2).
INTERNALIZATION_SURFACE_LIMIT = 3


def extract_last_intents(history_raw: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Extract skill intents from the most recent assistant message in raw
    history. Expects rows in DESC order (most recent first), as returned by
    ``database.get_chat_history(..., order="DESC")``.
    """
    if not history_raw:
        return []
    for row in history_raw:
        if row.get("role") == "assistant":
            monologues = row.get("internal_monologues", [])
            return [
                {"skill": m["skill_name"], "intent": m["intent"]}
                for m in monologues
                if "intent" in m
            ]
    return []


class AgentRuntime:
    def __init__(self, agent_manager: Any | None = None) -> None:
        if agent_manager is None:
            # default to the process-wide session manager singleton so cached
            # sessions (and the Chroma store) are shared across adapters
            from inland_empire.managers.agent_manager import (
                agent_manager as default_manager,
            )

            agent_manager = default_manager
        self._agent_manager = agent_manager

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

        # -- hydrate per-turn context (reads are always allowed) ----------
        history_raw = database.get_chat_history(
            canonical_id, limit=HISTORY_LIMIT, order="DESC"
        )
        # Order chronologically by id (created_at ties within a second are
        # not deterministic under ORDER BY created_at DESC).
        chat_history = [
            {"role": row["role"], "content": row["content"]}
            for row in sorted(history_raw, key=lambda item: item["id"])
        ]
        last_turn_intents = extract_last_intents(history_raw)

        from inland_empire.logic.user_memory_context import (
            build_user_memory_context,
        )

        memory_context = build_user_memory_context(
            canonical_id,
            now=datetime.now(timezone.utc),
            mode="chat",
        )
        pending_events = database.list_pending_internalization_events(
            canonical_id
        )
        surfaced_events = pending_events[:INTERNALIZATION_SURFACE_LIMIT]

        # -- engine turn --------------------------------------------------
        result = await session.observe(
            content,
            chat_history=chat_history,
            user_memory_context=memory_context,
            last_turn_intents=last_turn_intents,
            internalization_events=surfaced_events,
            source=source,
        )
        if surfaced_events:
            result.internalization_events = surfaced_events

        # -- save policy ---------------------------------------------------
        if save_policy == "save":
            self._persist_turn(
                canonical_id,
                content,
                result,
                source,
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
        user_msg_id = database.save_message(
            canonical_id, "user", content, env_context=env_context
        )
        database.save_message(
            canonical_id,
            "assistant",
            result.response,
            result.monologues,
            env_context=env_context,
        )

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
            from inland_empire.logic.fact_memory import (
                run_post_persist_memory_pipeline,
            )

            outcome = run_post_persist_memory_pipeline(canonical_id, user_msg_id)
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
