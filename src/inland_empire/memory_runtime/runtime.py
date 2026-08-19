"""Default memory-runtime implementation backed by runtime truth stores."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol

from inland_empire.logic.fact_memory import MemoryPipelineOutcome
from inland_empire.logic.user_memory_context import build_user_memory_context
from inland_empire.memory_runtime.contracts import (
    MemoryContextSnapshot,
    RecallTrace,
    RecallTraceItem,
    SituationContext,
    freeze_mapping,
)
from inland_empire.memory_runtime.episodic_search import (
    explicit_recall_query,
    recall_episodes,
)
from inland_empire.memory_runtime.source_policy import SourceContextPolicy
from inland_empire.persistence import runtime_store as database
from inland_empire.schemas.response_analysis import ResponseAnalysis

HISTORY_LIMIT = 8
INTERNALIZATION_SURFACE_LIMIT = 3
MEMORY_TOKEN_BUDGET = 1200
PROFILE_SLOT_LIMIT = 8
MEMORY_ENTRY_LIMIT = 12


class MemoryRuntime(Protocol):
    def prepare_turn(
        self,
        persona_id: str,
        content: str,
        *,
        source: Mapping[str, Any],
        now: datetime,
        response_analysis: ResponseAnalysis,
    ) -> MemoryContextSnapshot: ...

    def process_persisted_turn(
        self,
        persona_id: str,
        user_message_id: int,
        assistant_message_id: int,
        *,
        source: Mapping[str, Any],
    ) -> MemoryPipelineOutcome: ...


def estimate_tokens(rendered_text: str) -> int:
    """Versioned provider-independent estimator from the memory spec."""
    ascii_count = sum(ord(char) < 128 for char in rendered_text)
    non_ascii_count = len(rendered_text) - ascii_count
    return math.ceil(ascii_count / 4 + non_ascii_count)


def extract_last_intents(history_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in history_raw:
        if row.get("role") == "assistant":
            return [
                {"skill": item["skill_name"], "intent": item["intent"]}
                for item in row.get("internal_monologues", [])
                if "intent" in item and "skill_name" in item
            ]
    return []


def _rendered_tokens(kind: str, item: Mapping[str, Any]) -> int:
    rendered = f"[{kind}]\n{json.dumps(dict(item), ensure_ascii=False, sort_keys=True)}"
    return estimate_tokens(rendered)


class DefaultMemoryRuntime:
    def __init__(self, source_policy: SourceContextPolicy | None = None) -> None:
        self.source_policy = source_policy or SourceContextPolicy()

    def prepare_turn(
        self,
        persona_id: str,
        content: str,
        *,
        source: Mapping[str, Any],
        now: datetime,
        response_analysis: ResponseAnalysis,
    ) -> MemoryContextSnapshot:
        del response_analysis  # reserved selection input for later policies
        history_raw = database.get_chat_history(
            persona_id, limit=HISTORY_LIMIT, order="DESC"
        )
        history = [
            {"role": row["role"], "content": row["content"]}
            for row in sorted(history_raw, key=lambda item: item["id"])
        ]
        memory = build_user_memory_context(persona_id, now=now, mode="chat")
        pending = database.list_pending_internalization_events(persona_id)[
            :INTERNALIZATION_SURFACE_LIMIT
        ]

        selected_slots, selected_entries, trace_items, used = self._select_memories(
            list(memory.get("profile_slots") or []),
            list(memory.get("memory_entries") or []),
        )
        selected_episodes: list[dict[str, Any]] = []
        recall_query = explicit_recall_query(content)
        if recall_query:
            for episode in recall_episodes(persona_id, recall_query, limit=2):
                cost = _rendered_tokens("episodic_memory", episode)
                if used + cost > MEMORY_TOKEN_BUDGET:
                    continue
                selected_episodes.append(episode)
                used += cost
                trace_items.append(
                    RecallTraceItem(
                        kind="episodic_memory",
                        canonical_id=str(episode["episode_id"]),
                        reason=f"explicit_reference+{episode['match_reason']}",
                        score=float(episode["score"]),
                        estimated_tokens=cost,
                        source_message_ids=tuple(episode["source_message_ids"]),
                    )
                )
        sanitized_source = self.source_policy.sanitize(source)
        return MemoryContextSnapshot(
            recent_history=tuple(freeze_mapping(item) for item in history),
            profile_slots=tuple(freeze_mapping(item) for item in selected_slots),
            memory_entries=tuple(freeze_mapping(item) for item in selected_entries),
            recalled_episodes=tuple(
                freeze_mapping(item) for item in selected_episodes
            ),
            pending_events=tuple(freeze_mapping(item) for item in pending),
            last_turn_intents=tuple(
                freeze_mapping(item) for item in extract_last_intents(history_raw)
            ),
            situation=SituationContext(
                observed_at=now.isoformat(), source=freeze_mapping(sanitized_source)
            ),
            recall_trace=RecallTrace(
                policy_version="memory-context-v1",
                token_budget=MEMORY_TOKEN_BUDGET,
                estimated_tokens=used,
                items=tuple(trace_items),
            ),
        )

    def _select_memories(
        self,
        profile_slots: list[dict[str, Any]],
        memory_entries: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[RecallTraceItem], int]:
        selected_slots: list[dict[str, Any]] = []
        selected_entries: list[dict[str, Any]] = []
        trace: list[RecallTraceItem] = []
        used = 0
        categories = (
            ("profile_memory", profile_slots[:PROFILE_SLOT_LIMIT], selected_slots),
            ("semantic_memory", memory_entries[:MEMORY_ENTRY_LIMIT], selected_entries),
        )
        for kind, candidates, selected in categories:
            for item in candidates:
                cost = _rendered_tokens(kind, item)
                if used + cost > MEMORY_TOKEN_BUDGET:
                    continue
                selected.append(item)
                used += cost
                trace.append(
                    RecallTraceItem(
                        kind=kind,
                        canonical_id=str(item.get("memory_id") or f"{kind}:unknown"),
                        reason="current_runtime_truth+category_priority",
                        score=float(item.get("effective_confidence") or 0.0),
                        estimated_tokens=cost,
                    )
                )
        return selected_slots, selected_entries, trace, used

    def process_persisted_turn(
        self,
        persona_id: str,
        user_message_id: int,
        assistant_message_id: int,
        *,
        source: Mapping[str, Any],
    ) -> MemoryPipelineOutcome:
        del assistant_message_id, source
        from inland_empire.logic.fact_memory import run_post_persist_memory_pipeline

        return run_post_persist_memory_pipeline(persona_id, user_message_id)
