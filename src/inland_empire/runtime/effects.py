"""
Effect Intent protocol — separates cognitive results from persistence side effects.

Graph nodes produce EffectIntents. Adapters (CLI, browser, MCP) apply them
via an EffectApplier, only under an explicit save policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from inland_empire.types import UserId, as_thought_id


@dataclass
class EffectIntent:
    """A persistence side effect that a graph node wants the adapter to execute."""

    kind: str
    payload: dict[str, Any]
    idempotency_key: str
    phase: Literal["post_user_message", "post_turn"] = "post_turn"
    depends_on: list[str] = field(default_factory=list)


class EffectApplier(Protocol):
    """Protocol for adapter-side effect execution."""

    def apply(self, effects: list[EffectIntent]) -> dict[str, Any]:
        """Execute effects in phase order, respecting dependencies.

        Returns a dict mapping effect.kind -> result (e.g. message ids).
        """
        ...


class RuntimeStoreEffectApplier:
    """Apply graph effects to the selected runtime store with replay protection."""

    def __init__(self, user_id: UserId):
        self.user_id = user_id

    def apply(self, effects: list[EffectIntent]) -> dict[str, Any]:
        from inland_empire.persistence import runtime_store as database

        phase_order = {"post_user_message": 0, "post_turn": 1}
        results: dict[str, Any] = {}
        completed_kinds: set[str] = set()
        for effect in sorted(effects, key=lambda item: phase_order[item.phase]):
            missing = [dep for dep in effect.depends_on if dep not in completed_kinds]
            if missing:
                raise ValueError(
                    f"Effect {effect.kind!r} has unmet dependencies: {missing}"
                )

            metadata_key = f"applied_effect:{effect.idempotency_key}"
            if database.get_runtime_metadata(metadata_key) is not None:
                results[effect.kind] = {"status": "already_applied"}
                completed_kinds.add(effect.kind)
                continue

            if effect.kind == "record_thought_activation":
                result: Any = database.increment_user_thought_activation(
                    as_thought_id(str(effect.payload["user_thought_id"])),
                    self.user_id,
                    idempotency_key=effect.idempotency_key,
                )
            elif effect.kind == "advance_thought_research":
                # Atomic: progress + (internalization + pending event) + the
                # applied-effect marker, all in one transaction. Never applied
                # on ephemeral turns — the applier only runs under an explicit
                # save policy.
                result = database.advance_thought_research(
                    self.user_id,
                    as_thought_id(str(effect.payload["user_thought_id"])),
                    idempotency_key=effect.idempotency_key,
                )
                if result is None:
                    result = {"status": "noop"}
            else:
                raise ValueError(f"Unsupported effect kind: {effect.kind}")

            # The applied-effect marker is written by the repo function inside
            # the SAME transaction as the effect itself, so a crash between the
            # two can never cause a replay to apply twice.
            results[effect.kind] = result
            completed_kinds.add(effect.kind)
        return results


def build_idempotency_key(user_id: UserId, turn_id: str, effect_kind: str) -> str:
    """Build a stable idempotency key for a turn-scoped effect."""
    return f"{user_id}:{turn_id}:{effect_kind}"
