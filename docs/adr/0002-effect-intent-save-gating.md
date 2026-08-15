# ADR-0002: Effect-intent save-gating

- Status: accepted
- Date: 2026-08-14
- Decision log: docs/product_direction.md §10 (logged as "Thought progress/state transitions are save-gated EffectIntents; ephemeral observations never advance durable or cached progression.")

## Context

`AgentSession.observe()` runs the full cognitive pipeline, but a non-save turn must not pollute durable state or the cached session. Writes need a channel that adapters only apply under a save policy.

## Decision

- Thought progress/state transitions are save-gated `EffectIntent`s.
- Ephemeral observations never advance durable or cached progression.
- `AgentSession.observe()` never writes directly; it emits intents for the adapter's `EffectApplier` to execute.

## Consequences

- The `EffectIntent` is the only write channel.
- Adapters decide persistence by applying (or not applying) effects under a save policy.
