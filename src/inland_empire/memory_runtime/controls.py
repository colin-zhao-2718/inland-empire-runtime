"""Framework-neutral user controls for governed memory."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from inland_empire.persistence import runtime_store as database


class MemoryControlService:
    def list_pending(self, persona_id: str) -> list[dict[str, Any]]:
        return database.list_memory_candidates(persona_id, status="pending_review")

    def approve(
        self, persona_id: str, candidate_id: str, *, reason: str = ""
    ) -> dict[str, Any]:
        return database.decide_pending_memory_candidate(
            persona_id, candidate_id, approve=True, actor="user", reason=reason
        )

    def reject(
        self, persona_id: str, candidate_id: str, *, reason: str = ""
    ) -> dict[str, Any]:
        return database.decide_pending_memory_candidate(
            persona_id, candidate_id, approve=False, actor="user", reason=reason
        )

    def inspect(self, persona_id: str, memory_id: str) -> dict[str, Any] | None:
        return database.inspect_user_memory(persona_id, memory_id)

    def explain(self, persona_id: str, memory_id: str) -> dict[str, Any]:
        return {
            "memory": database.inspect_user_memory(persona_id, memory_id),
            "audit": database.list_memory_audit(persona_id, memory_id=memory_id),
        }

    def correct(
        self, persona_id: str, memory_id: str, value_text: str, *, reason: str = ""
    ) -> dict[str, Any]:
        return database.correct_user_memory(
            persona_id,
            memory_id,
            value_text,
            actor="user",
            reason=reason or "explicit user correction",
        )

    def retract(self, persona_id: str, memory_id: str, *, reason: str = "") -> bool:
        return database.retract_user_memory(
            persona_id, memory_id, actor="user", reason=reason
        )

    def forget(self, persona_id: str, memory_id: str) -> bool:
        return database.delete_user_memory(persona_id, memory_id)

    def list_current_state(self, persona_id: str) -> list[dict[str, Any]]:
        return database.list_active_relational_state(
            persona_id, now=datetime.now(timezone.utc)
        )

    def clear_current_state(self, persona_id: str, state_id: str) -> bool:
        return database.clear_relational_state(persona_id, state_id)

    def erase_all(self, persona_id: str) -> dict[str, int]:
        return database.delete_all_user_memory_data(persona_id)
