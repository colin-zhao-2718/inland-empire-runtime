# ADR-0004: Research resonance v1 contract

- Status: accepted
- Date: 2026-08-14
- Decision log: docs/product_direction.md §10 (logged as "Resonance retrieval contract v1: runtime-truth list researching IDs → rank within candidates → hydrate → threshold = fixed +1; deterministic trigger-semantics matching in v1 (no new vector index); `user_thought_triggers` stays internalized-only.")

## Context

Research resonance (thought progress) is a distinct mechanism from runtime activation and needs its own runtime-truth boundary. v1 must be offline-testable and deterministic.

## Decision

- Research resonance and runtime activation are separate mechanisms with separate events.
- Retrieval contract: runtime-truth list researching IDs → deterministic trigger-semantics match within candidates → runtime-truth hydrate → threshold hit = fixed +1.
- Only the single best-matching researching thought advances per turn.
- Raw vector scores are never used for weighting in v1.

## Consequences

- `user_thought_triggers` stays internalized-only (activation, not resonance).
- No new vector index in v1; a dedicated research vector index is a later option.
- Progress stays fixed (+1 / +0) until calibrated tiers exist behind real data.
