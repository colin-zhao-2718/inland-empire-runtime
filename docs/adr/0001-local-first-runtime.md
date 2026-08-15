# ADR-0001: Local-first runtime

- Status: accepted
- Date: 2026-08-14
- Decision log: docs/product_direction.md §10 (logged as "Postgres backend removed: the runtime is local-first (SQLite + Chroma). Postgres was added for a hosted web product that was dropped; a hosted/multi-user deployment would be a new decision, not a default. `DATABASE_BACKEND=postgres` is rejected; do not re-add a hosted backend as a default.")

## Context

The Postgres backend had been added for a hosted web product that was later dropped. The engine is a local, personal narrative journal, so a hosted database is the wrong default.

## Decision

- Remove the Postgres backend; the runtime is local-first (SQLite + Chroma).
- `DATABASE_BACKEND=postgres` raises; `=auto` and `=sqlite` both select SQLite.
- Chroma is always the vector layer.
- A hosted/multi-user deployment would be a new decision, not a default.

## Consequences

- `persistence.runtime_store` is the single entry point for runtime call sites.
- There is no facade layer (see 0007).
- Explorers must not re-add a hosted backend as a default.
