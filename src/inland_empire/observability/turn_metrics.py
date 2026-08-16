"""Per-turn pipeline metrics for the real-LLM diversity evaluation.

One ``TurnMetrics`` instance lives per ``observe()`` call (threaded through a
``ContextVar`` so nested async nodes can all increment it). The transport
layer bumps ``llm_call_count`` on every provider invocation; cognition and
narrative nodes bump retry/fallback counters and attach similarity/overlap
values; ``agent.py`` records ``turn_latency_ms`` and snapshots everything into
``turn_trace["metrics"]`` for the CLI, GUI, and eval script.
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from typing import Any


class TurnMetrics:
    """Mutable counters for one cognitive turn."""

    def __init__(self) -> None:
        self.llm_call_count = 0
        self.retry_count = 0
        self.fallback_count = 0
        self.sibling_retry_count = 0
        self.synthesis_repair_count = 0
        self.lore_query_count = 0
        self.lore_latency_ms = 0.0
        self.lore_max_relevance = 0.0
        self.lore_adopted = False
        self.skill_pair_max_cosine = 0.0
        self.voice_lengths: list[int] = []
        self.synthesis_voice_overlap = 0.0
        self._started_at = time.monotonic()
        self.turn_latency_ms = 0.0

    def finish(self) -> TurnMetrics:
        """Record total turn latency; call once at the end of the turn."""
        self.turn_latency_ms = round((time.monotonic() - self._started_at) * 1000, 1)
        return self

    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_call_count": self.llm_call_count,
            "retry_count": self.retry_count,
            "fallback_count": self.fallback_count,
            "sibling_retry_count": self.sibling_retry_count,
            "synthesis_repair_count": self.synthesis_repair_count,
            "lore_query_count": self.lore_query_count,
            "lore_latency_ms": round(self.lore_latency_ms, 1),
            "lore_max_relevance": round(self.lore_max_relevance, 3),
            "lore_adopted": self.lore_adopted,
            "skill_pair_max_cosine": round(self.skill_pair_max_cosine, 3),
            "voice_lengths": self.voice_lengths,
            "synthesis_voice_overlap": round(self.synthesis_voice_overlap, 3),
            "turn_latency_ms": self.turn_latency_ms,
        }


_metrics_var: ContextVar[TurnMetrics | None] = ContextVar(
    "turn_metrics", default=None
)


def reset_metrics() -> TurnMetrics:
    """Start a fresh per-turn metrics object for the current context."""
    metrics = TurnMetrics()
    _metrics_var.set(metrics)
    return metrics


def current_metrics() -> TurnMetrics:
    """Return the turn metrics, lazily creating a no-op-scoped one if unset."""
    metrics = _metrics_var.get()
    if metrics is None:
        metrics = TurnMetrics()
        _metrics_var.set(metrics)
    return metrics
