"""Runtime persistence boundary.

The Postgres backend was removed (decision 2026-08-14, see
docs/product_direction.md §10): the runtime is local-first. `DATABASE_BACKEND`
is accepted for compatibility — "auto" and "sqlite" both select SQLite;
"postgres" raises. The vector layer is always Chroma.

This module explicitly re-exports the SQLite barrel (`persistence.sqlite`) so
the interface is visible to type checkers, grep, and IDE navigation. There is
no dynamic `__getattr__` forwarding and no facade layer: the implementation
lives directly under `persistence/sqlite/`. A guardrail test
(`tests/test_persistence_boundary.py`) fails if the barrel grows a name this
module forgets to re-export.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType

from inland_empire.settings import (
    SUPPORTED_BACKENDS,
    RuntimeStoreConfigurationError,
)

from .sqlite import (
    DB_PATH,
    acknowledge_internalization_events,
    advance_thought_research,
    claim_memory_maintenance_job,
    clear_chat_history,
    clear_relational_state,
    complete_memory_maintenance_job,
    conversation_fts_status,
    correct_user_memory,
    create_user,
    create_user_thought,
    decide_pending_memory_candidate,
    delete_all_user_memory_data,
    delete_user_memory,
    derive_is_activatable,
    enqueue_memory_maintenance_job,
    fail_memory_maintenance_job,
    find_game_seeded_thought_definition,
    get_chat_history,
    get_conversation_window,
    get_db,
    get_message_by_id,
    get_previous_user_message,
    get_runtime_metadata,
    get_runtime_metadata_json,
    get_runtime_thought_payload,
    get_thought_definition,
    get_user_by_username,
    get_user_profile,
    increment_skill_usage,
    increment_user_thought_activation,
    inspect_user_memory,
    list_active_relational_state,
    list_current_entry_memories,
    list_current_slot_memories,
    list_eligible_user_thought_ids,
    list_memory_audit,
    list_memory_candidates,
    list_pending_internalization_events,
    list_researching_user_thought_ids,
    list_slot_memories,
    list_unsummarized_user_messages,
    list_user_runtime_thought_payloads,
    list_user_skill_stats,
    mark_memory_window_summarized,
    memory_maintenance_health,
    merge_user_memory_candidates,
    merge_user_memory_slot_candidates,
    rebuild_conversation_fts,
    remove_thought,
    retract_user_memory,
    rollback_messages,
    save_message,
    save_turn_with_memory_job,
    search_conversations,
    set_db_path,
    set_runtime_metadata,
    set_runtime_metadata_json,
    stage_memory_candidates,
    sync_user_thought_runtime_payloads,
    update_last_login,
    update_message_content,
    update_user_profile,
    update_user_thoughts,
    upsert_memory_checkpoint_for_user_turn,
    upsert_thought_definition,
    upsert_user_skill_stats,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DB_PATH",
    "RuntimeStoreConfigurationError",
    "SUPPORTED_BACKENDS",
    "acknowledge_internalization_events",
    "active_backend",
    "advance_thought_research",
    "clear_chat_history",
    "clear_relational_state",
    "claim_memory_maintenance_job",
    "complete_memory_maintenance_job",
    "correct_user_memory",
    "conversation_fts_status",
    "configured_backend",
    "create_user",
    "create_user_thought",
    "derive_is_activatable",
    "decide_pending_memory_candidate",
    "delete_all_user_memory_data",
    "delete_user_memory",
    "find_game_seeded_thought_definition",
    "enqueue_memory_maintenance_job",
    "fail_memory_maintenance_job",
    "get_chat_history",
    "get_conversation_window",
    "get_db",
    "get_message_by_id",
    "get_previous_user_message",
    "get_runtime_metadata",
    "get_runtime_metadata_json",
    "get_runtime_thought_payload",
    "get_store",
    "get_thought_definition",
    "get_user_by_username",
    "get_user_profile",
    "increment_skill_usage",
    "increment_user_thought_activation",
    "inspect_user_memory",
    "init_db",
    "list_current_entry_memories",
    "list_active_relational_state",
    "list_memory_audit",
    "list_memory_candidates",
    "list_current_slot_memories",
    "list_eligible_user_thought_ids",
    "list_pending_internalization_events",
    "list_researching_user_thought_ids",
    "list_slot_memories",
    "list_unsummarized_user_messages",
    "list_user_runtime_thought_payloads",
    "list_user_skill_stats",
    "mark_memory_window_summarized",
    "memory_maintenance_health",
    "save_turn_with_memory_job",
    "merge_user_memory_candidates",
    "merge_user_memory_slot_candidates",
    "remove_thought",
    "retract_user_memory",
    "rebuild_conversation_fts",
    "rollback_messages",
    "runtime_backend_name",
    "save_message",
    "search_conversations",
    "set_db_path",
    "set_runtime_metadata",
    "set_runtime_metadata_json",
    "stage_memory_candidates",
    "sync_user_thought_runtime_payloads",
    "update_last_login",
    "update_message_content",
    "update_user_profile",
    "update_user_thoughts",
    "upsert_memory_checkpoint_for_user_turn",
    "upsert_thought_definition",
    "upsert_user_skill_stats",
    "vector_backend_name",
]


def configured_backend() -> str:
    raw = os.getenv("DATABASE_BACKEND", "auto").strip().lower() or "auto"
    if raw not in SUPPORTED_BACKENDS:
        if raw == "postgres":
            raise RuntimeStoreConfigurationError(
                "The Postgres backend was removed (local-first decision). "
                "Use SQLite: unset DATABASE_BACKEND or set it to 'sqlite'."
            )
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise RuntimeStoreConfigurationError(
            f"Unsupported DATABASE_BACKEND={raw!r}. Expected one of: {supported}."
        )
    return raw


def active_backend() -> str:
    # validate so DATABASE_BACKEND=postgres (removed) fails loudly here too,
    # consistent with get_store()
    configured_backend()
    return "sqlite"


def get_store() -> ModuleType:
    # validate the configured backend on every store access so misconfiguration
    # (e.g. the removed "postgres" value) fails loudly
    configured_backend()
    from . import sqlite

    return sqlite


def runtime_backend_name() -> str:
    return "sqlite"


def vector_backend_name() -> str:
    return "chroma"


def init_db() -> None:
    # routed through get_store() so misconfiguration fails loudly, matching the
    # behavior of every other runtime call
    return get_store().init_db()
