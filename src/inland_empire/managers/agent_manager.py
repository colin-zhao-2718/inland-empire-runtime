"""
Agent Manager — cached session lifecycle.

Builds ``AgentSession`` instances from storage, caches them in memory,
and provides the same bootstrap-repair-index-sync sequence that
``SessionManager`` performs today.

When the web layer is removed (Step 5), this becomes the sole session
lifecycle manager. Until then it coexists with ``SessionManager``.
"""

from __future__ import annotations

import logging
from typing import Any

from inland_empire.agent import AgentSession
from inland_empire.core.psyche_model import (
    BaseAttributes,
    Thought,
    UserProfile,
    UserPsyche,
)
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.memory.vector_store import create_memory_store
from inland_empire.persistence import runtime_store as database

logger = logging.getLogger("InlandEmpire.AgentManager")


class SessionNotFoundError(Exception):
    """Raised when a persona row does not exist in storage."""


class AgentManager:
    """Cached session lifecycle for agent personas.

    Sessions are built once on first access and held in memory.
    Call ``clear_session()`` to force a rebuild on next access.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, AgentSession] = {}   # canonical user_id → session
        self._aliases: dict[str, str] = {}              # requested name → canonical user_id
        self._memory_store = create_memory_store()
        self._thought_cabinet = ThoughtCabinet(interval=3)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_session(self, persona_id: str) -> AgentSession:
        """Return a cached session or bootstrap one from storage.

        Raises ``SessionNotFoundError`` if no user row exists for
        *persona_id* (either as username or as raw user_id).

        Sessions are cached under the canonical user_id (UUID).  If
        *persona_id* is a username, an alias is stored so that future
        lookups by username or UUID hit the same session.
        """
        # Resolve alias chain to canonical id.
        canonical = self._aliases.get(persona_id, persona_id)
        if canonical in self._sessions:
            # Also alias the original request key if it's different.
            if persona_id != canonical:
                self._aliases[persona_id] = canonical
            return self._sessions[canonical]

        # Check the users table via get_user_by_username (works for
        # usernames) and fall back to a raw UUID lookup.
        user_row = database.get_user_by_username(persona_id)
        if user_row is not None:
            user_id = _row_value(user_row, "id")
        else:
            user_id = persona_id

        profile = database.get_user_profile(user_id)
        if profile is None:
            raise SessionNotFoundError(
                f"No user found for persona_id={persona_id!r}"
            )

        session = self._build_session(user_id, profile)
        self._sessions[user_id] = session
        if persona_id != user_id:
            self._aliases[persona_id] = user_id
        return session

    def clear_session(self, persona_id: str) -> None:
        """Remove the cached session for *persona_id*.

        The next call to ``get_session()`` will bootstrap a fresh one
        from storage.
        """
        canonical = self._aliases.pop(persona_id, persona_id)
        self._sessions.pop(canonical, None)

    def build_ephemeral_session(self, persona_id: str) -> AgentSession:
        """Build a transient one-shot session with no storage backing.

        Used by the runtime for uninitialized personas on ephemeral turns
        (nothing durable or cached is touched).
        """
        user_psyche = UserPsyche(
            user_id=persona_id,
            base_attributes=BaseAttributes(),
            thoughts=[],
        )
        return AgentSession(
            persona_id=persona_id,
            user_psyche=user_psyche,
            memory_store=self._memory_store,
            thought_cabinet=self._thought_cabinet,
        )

    # ------------------------------------------------------------------
    # Bootstrap
    # ------------------------------------------------------------------

    def _build_session(
        self, persona_id: str, profile: UserProfile
    ) -> AgentSession:
        thoughts = list(profile.thoughts)

        # -- repair / sync -------------------------------------------------
        needs_runtime_sync = any(
            not thought.user_thought_id or not thought.thought_definition_id
            for thought in thoughts
        )
        if self._ensure_thought_narrative_consistency(
            persona_id, thoughts
        ) or needs_runtime_sync:
            database.update_user_thoughts(persona_id, thoughts)

        # -- build psyche ---------------------------------------------------
        user_psyche = UserPsyche(
            user_id=persona_id,
            base_attributes=profile.base_attributes,
            thoughts=thoughts,
            skill_stats={s.skill_name: s for s in profile.skills},
        )

        # -- sync vector index ----------------------------------------------
        try:
            self._memory_store.sync_user_thought_triggers(
                persona_id,
                [t.model_dump() for t in user_psyche.thoughts],
            )
        except Exception as exc:
            logger.warning(
                "Failed to sync user thought trigger index for %s: %s",
                persona_id,
                exc,
            )

        # -- build session --------------------------------------------------
        return AgentSession(
            persona_id=persona_id,
            user_psyche=user_psyche,
            memory_store=self._memory_store,
            thought_cabinet=self._thought_cabinet,
        )

    # ------------------------------------------------------------------
    # Thought narrative repair
    #
    # Mirrors SessionManager._ensure_thought_narrative_consistency and
    # its helpers.  When SessionManager is removed these become the
    # canonical implementation.
    # ------------------------------------------------------------------

    def _ensure_thought_narrative_consistency(
        self, persona_id: str, thoughts: list[Thought]
    ) -> bool:
        """Repair missing narrative text from thought_definitions.

        Returns True if any thought was updated.
        """
        needs_update = False
        try:
            for thought in thoughts:
                definition = self._resolve_definition_for_thought(
                    persona_id=persona_id,
                    thought=thought,
                )
                if not definition:
                    continue
                if self._apply_definition_to_thought(
                    thought=thought, definition=definition
                ):
                    logger.info(
                        "Repairing narrative for thought [%s] from "
                        "thought_definitions",
                        thought.name,
                    )
                    needs_update = True
        except Exception as exc:
            logger.warning("Error repairing thought narratives: %s", exc)
        return needs_update

    @staticmethod
    def _resolve_definition_for_thought(
        *,
        persona_id: str,
        thought: Thought,
    ) -> dict[str, Any] | None:
        explicit_id = str(thought.thought_definition_id or "").strip()
        if explicit_id:
            definition = database.get_thought_definition(explicit_id)
            if definition:
                return definition

        source_type = str(thought.source_type or "").strip().lower()
        if source_type == "user_generated":
            return None

        return database.find_game_seeded_thought_definition(
            thought_definition_id=explicit_id or None,
            legacy_id=str(thought.id or "").strip() or None,
            name=thought.name,
            english_name=thought.english_name,
        )

    @staticmethod
    def _apply_definition_to_thought(
        *,
        thought: Thought,
        definition: dict[str, Any],
    ) -> bool:
        updated = False
        definition_id = str(definition.get("thought_definition_id") or "").strip()

        # canonical identity fields
        authoritative_fields = {
            "thought_definition_id": definition_id,
            "source_type": definition.get("source_type"),
            "name": definition.get("name"),
            "english_name": definition.get("english_name"),
        }
        for key, canonical_value in authoritative_fields.items():
            if canonical_value in {None, ""}:
                continue
            if getattr(thought, key) != canonical_value:
                setattr(thought, key, canonical_value)
                updated = True

        # narrative / mechanical fallbacks
        defaults = {
            "problem": definition.get("problem", ""),
            "resolution": definition.get("resolution", ""),
            "required_progress": int(
                definition.get("required_progress", 10) or 10
            ),
            "image_prompt": definition.get("image_prompt", ""),
            "image_url": definition.get("image_url"),
            "trigger_semantics": definition.get("trigger_semantics", []),
            "semantic_text_version": definition.get("semantic_text_version"),
            "definition_updated_at": definition.get("updated_at"),
        }

        for key, fallback_value in defaults.items():
            current_value = getattr(thought, key)
            if key in {"problem", "resolution"}:
                current_text = str(current_value or "")
                if current_text.strip() and len(current_text.strip()) >= 5:
                    continue
            elif key == "required_progress":
                if current_value == fallback_value:
                    continue
            elif key == "trigger_semantics":
                if current_value:
                    continue
            elif current_value not in {None, ""}:
                continue

            if fallback_value is None:
                continue
            if isinstance(fallback_value, str) and not fallback_value:
                continue
            if isinstance(fallback_value, list) and not fallback_value:
                continue

            setattr(thought, key, fallback_value)
            updated = True

        return updated


def _row_value(row: Any, key: str) -> Any:
    """Read *key* from a sqlite3.Row or dict, returning None on miss."""
    if row is None:
        return None
    if hasattr(row, "keys"):
        try:
            return row[key]
        except (IndexError, KeyError):
            return None
    if isinstance(row, dict):
        return row.get(key)
    return None


agent_manager = AgentManager()
