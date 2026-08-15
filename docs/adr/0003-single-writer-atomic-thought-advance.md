# ADR-0003: Single-writer atomic thought advance

- Status: accepted
- Date: 2026-08-14
- Decision log: docs/product_direction.md §10 (logged as "Single writer: thought `progress`/`state` are persisted only by the atomic `advance_thought_research` effect; the psyche snapshot stops persisting those fields (CLI's snapshot overwrite after effect application is the clobber to remove).")

## Context

The CLI applied effects first, then batch-overwrote all thought fields from the stale psyche snapshot, clobbering effect-driven progress. Thought progress and state need exactly one writer, and the transition must be atomic.

## Decision

- Single writer rule: only the atomic `advance_thought_research` effect persists thought `progress`/`state`.
- Snapshots (`update_user_thoughts` / `sync_user_thought_runtime_payloads`) may insert rows but never overwrite `progress`/`state`/`is_activatable`.
- Progress update + internalization + pending-event creation happen in one transaction.
- The applied-effect idempotency marker is claimed inside the same transaction (`INSERT OR IGNORE` + rowcount under `BEGIN IMMEDIATE`; a rollback rolls the claim back).

## Consequences

- There is no separate internalization effect.
- The psyche snapshot stops persisting progress/state fields.
- Explorers must not reintroduce snapshot overwrites of thought progress/state.
