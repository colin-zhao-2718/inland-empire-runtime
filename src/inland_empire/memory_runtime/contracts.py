"""Immutable contracts for context recalled before a cognitive turn."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


def freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Copy and recursively freeze JSON-like mappings."""
    frozen: dict[str, Any] = {}
    for key, item in (value or {}).items():
        if isinstance(item, Mapping):
            frozen[str(key)] = freeze_mapping(item)
        elif isinstance(item, list | tuple):
            frozen[str(key)] = tuple(
                freeze_mapping(part) if isinstance(part, Mapping) else part
                for part in item
            )
        else:
            frozen[str(key)] = item
    return MappingProxyType(frozen)


def thaw_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a mutable JSON-compatible copy for legacy state consumers."""
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            result[key] = thaw_mapping(item)
        elif isinstance(item, tuple):
            result[key] = [
                thaw_mapping(part) if isinstance(part, Mapping) else part
                for part in item
            ]
        else:
            result[key] = item
    return result


@dataclass(frozen=True)
class RecallTraceItem:
    kind: str
    canonical_id: str
    reason: str
    score: float
    estimated_tokens: int
    source_message_ids: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "canonical_id": self.canonical_id,
            "reason": self.reason,
            "score": self.score,
            "estimated_tokens": self.estimated_tokens,
            "source_message_ids": list(self.source_message_ids),
        }


@dataclass(frozen=True)
class RecallTrace:
    policy_version: str
    token_budget: int
    estimated_tokens: int
    items: tuple[RecallTraceItem, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "token_budget": self.token_budget,
            "estimated_tokens": self.estimated_tokens,
            "items": [item.as_dict() for item in self.items],
        }


@dataclass(frozen=True)
class SituationContext:
    observed_at: str
    source: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def as_source_dict(self) -> dict[str, Any]:
        return thaw_mapping(self.source)


@dataclass(frozen=True)
class MemoryContextSnapshot:
    recent_history: tuple[Mapping[str, Any], ...] = ()
    recalled_episodes: tuple[Mapping[str, Any], ...] = ()
    profile_slots: tuple[Mapping[str, Any], ...] = ()
    memory_entries: tuple[Mapping[str, Any], ...] = ()
    current_state: tuple[Mapping[str, Any], ...] = ()
    thought_context: tuple[Mapping[str, Any], ...] = ()
    pending_events: tuple[Mapping[str, Any], ...] = ()
    skill_stats: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    last_turn_intents: tuple[Mapping[str, Any], ...] = ()
    situation: SituationContext = field(
        default_factory=lambda: SituationContext(observed_at="")
    )
    recall_trace: RecallTrace = field(
        default_factory=lambda: RecallTrace("memory-context-v1", 0, 0)
    )

    def chat_history_dicts(self) -> list[dict[str, Any]]:
        return [thaw_mapping(item) for item in self.recent_history]

    def memory_context_dict(self) -> dict[str, Any]:
        return {
            "mode": "chat",
            "profile_slots": [thaw_mapping(item) for item in self.profile_slots],
            "memory_entries": [thaw_mapping(item) for item in self.memory_entries],
            "current_state": [thaw_mapping(item) for item in self.current_state],
            "recalled_episodes": [
                thaw_mapping(item) for item in self.recalled_episodes
            ],
        }

    def last_turn_intent_dicts(self) -> list[dict[str, Any]]:
        return [thaw_mapping(item) for item in self.last_turn_intents]

    def pending_event_dicts(self) -> list[dict[str, Any]]:
        return [thaw_mapping(item) for item in self.pending_events]
