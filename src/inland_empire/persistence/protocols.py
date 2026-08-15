from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from inland_empire.core.psyche_model import BaseAttributes, Thought, UserProfile


class RuntimeStoreProtocol(Protocol):
    DB_PATH: str

    def init_db(self) -> None: ...
    def create_user(self, username: str, password_hash: str) -> str: ...
    def get_user_by_username(self, username: str) -> Any | None: ...
    def update_last_login(self, user_id: str) -> None: ...
    def get_user_profile(self, user_id: str) -> UserProfile | None: ...
    def update_user_profile(
        self,
        user_id: str,
        base_attributes: BaseAttributes | dict[str, int],
        has_onboarded: bool = True,
    ) -> None: ...
    def save_message(
        self,
        user_id: str,
        role: str,
        content: str,
        internal_monologues: list[dict] | None = None,
        env_context: dict | None = None,
    ) -> int: ...
    def get_chat_history(
        self, user_id: str, limit: int = 50, order: str = "ASC"
    ) -> list[dict]: ...
    def rollback_messages(self, user_id: str, message_id: int) -> None: ...
    def clear_chat_history(self, user_id: str) -> None: ...
    def get_message_by_id(self, user_id: str, message_id: int) -> dict | None: ...
    def get_previous_user_message(
        self, user_id: str, before_message_id: int
    ) -> dict | None: ...
    def update_message_content(
        self,
        user_id: str,
        message_id: int,
        content: str,
        internal_monologues: list[dict],
    ) -> None: ...
    def upsert_thought_definition(self, **kwargs: Any) -> None: ...
    def get_thought_definition(
        self, thought_definition_id: str
    ) -> dict[str, Any] | None: ...
    def find_game_seeded_thought_definition(
        self,
        *,
        thought_definition_id: str | None = None,
        legacy_id: str | None = None,
        name: str = "",
        english_name: str = "",
    ) -> dict[str, Any] | None: ...
    def create_user_thought(
        self,
        *,
        user_id: str,
        thought_definition_id: str,
        state: Any = "discovered",
        progress: int = 0,
        user_thought_id: str | None = None,
    ) -> str: ...
    def list_eligible_user_thought_ids(self, user_id: str) -> list[str]: ...
    def list_researching_user_thought_ids(self, user_id: str) -> list[str]: ...
    def advance_thought_research(
        self, user_id: str, user_thought_id: str, amount: int = 1
    ) -> dict[str, Any] | None: ...
    def list_pending_internalization_events(
        self, user_id: str
    ) -> list[dict[str, Any]]: ...
    def acknowledge_internalization_events(
        self, user_id: str, event_ids: list[str]
    ) -> None: ...
    def get_runtime_thought_payload(
        self, user_thought_id: str, user_id: str
    ) -> dict[str, Any] | None: ...
    def list_user_runtime_thought_payloads(
        self, user_id: str
    ) -> list[dict[str, Any]]: ...
    def increment_user_thought_activation(
        self, user_thought_id: str, user_id: str
    ) -> None: ...
    def set_user_thought_state(
        self,
        user_thought_id: str,
        user_id: str,
        new_state: Any,
        progress: int | None = None,
    ) -> None: ...
    def update_user_thoughts(
        self, user_id: str, thoughts: list[Thought] | list[dict[str, Any]]
    ) -> None: ...
    def sync_user_thought_runtime_payloads(
        self,
        user_id: str,
        thoughts: list[dict[str, Any]],
        *,
        prune_missing: bool = True,
    ) -> None: ...
    def list_user_skill_stats(self, user_id: str) -> dict[str, dict[str, str | int]]: ...
    def upsert_user_skill_stats(self, **kwargs: Any) -> None: ...
    def increment_skill_usage(
        self,
        user_id: str,
        active_skills: list[str] | None,
        resonated_skill: str | None,
    ) -> None: ...
    def get_runtime_metadata(self, key: str) -> str | None: ...
    def set_runtime_metadata(self, key: str, value: str) -> None: ...
    def get_runtime_metadata_json(self, key: str) -> dict[str, Any] | None: ...
    def set_runtime_metadata_json(self, key: str, value: dict[str, Any]) -> None: ...
    def upsert_memory_checkpoint_for_user_turn(
        self,
        user_id: str,
        user_message_id: int,
        now: datetime,
    ) -> dict[str, object]: ...
    def list_unsummarized_user_messages(
        self,
        user_id: str,
        last_summarized_message_id: int | None,
    ) -> list[dict[str, object]]: ...
    def merge_user_memory_candidates(
        self,
        user_id: str,
        candidates: list[dict[str, object]],
        now: datetime,
        mode: str,
    ) -> None: ...
    def merge_user_memory_slot_candidates(
        self,
        user_id: str,
        candidates: list[dict[str, object]],
        now: datetime,
        mode: str,
    ) -> None: ...
    def mark_memory_window_summarized(
        self,
        user_id: str,
        last_summarized_message_id: int,
        now: datetime,
        mode: str,
    ) -> None: ...
    def list_current_slot_memories(self, user_id: str) -> list[dict[str, object]]: ...
    def list_current_entry_memories(self, user_id: str) -> list[dict[str, object]]: ...
    def list_slot_memories(self, user_id: str) -> list[dict[str, object]]: ...
