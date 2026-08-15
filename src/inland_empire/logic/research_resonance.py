"""
Research resonance — deterministic trigger-semantics matching.

Tracer bullet for the thought-progress mechanic
(docs/product_direction.md §7.1e): runtime truth lists researching thought
IDs, the matcher ranks those candidates against the turn's message, and a
threshold hit yields a fixed +1 (never a raw vector score).

The match is deliberately dumb and stable: a trigger term counts as a hit when
it appears in the message (case-insensitive substring). The best candidate is
the one with the most distinct hits; ties resolve to the first candidate in
the given order (callers order by recency). No embedding scores, no fuzzy
matching — v1 is deterministic and offline-testable.
"""

from __future__ import annotations

from typing import Any

from inland_empire.utils.thought_identity import normalize_trigger_semantics


def match_research_resonance(
    message: str, thought_payloads: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the best-matching researching thought payload, or None.

    A thought must have at least one trigger hit to resonate; ties resolve to
    the first payload in list order (callers supply recency order).
    """
    text = (message or "").lower()
    best: dict[str, Any] | None = None
    best_score = 0
    for payload in thought_payloads:
        triggers = [
            str(term).lower()
            for term in normalize_trigger_semantics(
                payload.get("trigger_semantics")
            )
            if str(term).strip()
        ]
        if not triggers:
            continue
        score = sum(1 for term in triggers if term and term in text)
        if score > best_score:
            best_score = score
            best = payload
    return best if best_score >= 1 else None


def resonance_hit_count(
    message: str, thought_payload: dict[str, Any]
) -> int:
    """Number of distinct trigger terms of *thought_payload* found in message."""
    text = (message or "").lower()
    triggers = [
        str(term).lower()
        for term in normalize_trigger_semantics(
            thought_payload.get("trigger_semantics")
        )
        if str(term).strip()
    ]
    return sum(1 for term in triggers if term and term in text)
