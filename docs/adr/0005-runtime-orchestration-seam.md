# ADR-0005: Runtime orchestration seam

- Status: accepted
- Date: 2026-08-14
- Decision log: docs/product_direction.md §10 (logged as "Runtime orchestration seam: `AgentRuntime.observe(persona_id, content, save_policy)` owns per-turn context hydration and save-gated effect application; `AgentSession.observe()` remains the effect-producing engine boundary (no direct durable writes).")

## Context

Adapters were doing their own context hydration and persistence orchestration, blurring the engine/durability boundary. A thin orchestration layer should own that work so adapters stay simple.

## Decision

- `AgentRuntime.observe(persona_id, content, save_policy)` owns per-turn context hydration and save-gated effect application.
- `AgentSession.observe()` remains the effect-producing engine boundary (no direct durable writes).
- Adapters are thin layers over `AgentRuntime`.

## Consequences

- Adapters (CLI, GUI, future MCP) consume `observe()`; they do not bypass it.
- Context is hydrated on every turn regardless of save policy; only writes and event consumption are save-gated.
