# Postgres / pgvector Foundation

This document describes the Neon Postgres storage boundary and the pgvector
runtime foundation. The default runtime selection is `DATABASE_BACKEND=auto`:
use hosted Postgres + pgvector when configured and reachable, otherwise fall
back to local SQLite + Chroma.

## Current Runtime

Local fallback continues to use:

```text
SQLite runtime truth -> Chroma vector ranking/reference -> SQLite hydration
```

Runtime call sites should import `persistence.runtime_store`. The legacy
`persistence.sqlite_store` facade remains for compatibility with older scripts
and focused repository internals.

## Table Ownership

Canonical runtime truth in Postgres maps to the current SQLite tables:

- `users`, `user_profiles`
- `thought_definitions`, `user_thoughts`, `user_skills`
- `chat_messages`
- `user_memories`, `user_memory_evidence`, `user_memory_checkpoints`
- `runtime_metadata`

Vector/reference tables map to current Chroma collections:

- `thought_reference_corpus`
  - Reference corpus for game-seeded thought definitions.
  - Row ID is `thought_definition_id`.
- `user_thought_triggers`
  - Routing index for owned, activatable thoughts.
  - Row ID is `user_thought_id`.
  - This table is a ranking cache; truth remains in `user_thoughts` and
    `thought_definitions`.
- `skill_dialogues`
  - Style/lore corpus for skill voice lookup.
- `memory_vectors`
  - Optional compatibility target for the legacy/general
    `inland_empire_memories` Chroma collection.

Legacy Chroma `thought_triggers` remains debug/compatibility only and should not
become production runtime truth.

## Activation Boundary

The production target should preserve the current activation contract:

```text
runtime truth eligibility -> vector ranking within candidates -> runtime truth hydrate
```

For Postgres/pgvector this means:

1. Query `user_thoughts` for the current user's internalized, activatable
   `user_thought_id`s.
2. Rank only those candidates in `user_thought_triggers`.
3. Hydrate the selected row by joining `user_thoughts` to
   `thought_definitions`.

Metadata in vector tables is for trace/debug/cache validation. It must not
override canonical runtime fields.

## Config Boundary

Use `DATABASE_BACKEND=auto` plus `DATABASE_URL` or `POSTGRES_URL` to prefer
hosted Postgres + pgvector while retaining local fallback. `DATABASE_BACKEND`
also accepts `sqlite` to force local runtime and `postgres` to fail fast if
hosted storage is unavailable. The application does not run Neon migrations or
bootstrap data automatically. Keep credentials in local environment or hosting
secrets only.

The Neon project currently targeted for this foundation is:

- Project ID: `jolly-heart-58548298`
- Default branch: `main`
- Database: `neondb`

## Readiness Check

Use the dry-run audit to compare current SQLite/Chroma shape with the planned
schema:

```bash
.venv/bin/python scripts/audit_postgres_foundation.py
```

The audit is static/local. It does not connect to Neon, apply migrations, or
move data.

Runtime Postgres commands are explicit:

```bash
DATABASE_URL=... .venv/bin/python scripts/bootstrap_postgres_data.py --embed
DATABASE_URL=... .venv/bin/python scripts/audit_postgres_runtime.py
DATABASE_URL=... .venv/bin/python scripts/compare_storage_parity.py
```

After applying the schema to a temporary Neon branch, use
`src/inland_empire/persistence/postgres/probes/thought_activation_parity.sql` to verify
the production target preserves the activation order:

```text
runtime truth eligibility -> pgvector ranking within candidates -> runtime truth hydrate
```

The expected selected `user_thought_id` is `uth_rain`; `uth_locked` has a closer
vector but must be ignored because runtime truth marks it ineligible.
