# Runtime Architecture Notes

This document describes the current code, not the future production target.

## Runtime Truth

Call sites import `persistence.runtime_store`, which selects the configured
runtime backend. `DATABASE_BACKEND=auto` is the default: it uses Postgres when
`DATABASE_URL` or `POSTGRES_URL` is configured and reachable, otherwise it falls
back to the existing local `persistence.sqlite_store` compatibility facade over
focused repositories under `src/inland_empire/persistence/sqlite/`.

Core runtime tables include:

- `users`
- `user_profiles`
- `thought_definitions`
- `user_thoughts`
- `user_skills`
- `chat_messages`
- `user_memories`
- `user_memory_evidence`
- `user_memory_checkpoints`
- `runtime_metadata`

`thought_definitions` is canonical for game-seeded thought content. Session
loading may repair incomplete runtime thoughts from this table before building
`UserPsyche`.

## Vector Collections

Vector retrieval follows the same runtime selection. Hosted mode uses pgvector;
local fallback uses Chroma.

- `user_thought_triggers`
  - Routing index for the current user's owned, activatable thoughts.
  - Synced from the hydrated session inventory.
  - Used by thought activation after runtime truth eligibility filtering.

- `thought_reference_corpus`
  - Game-seeded reference corpus built from source thought definitions.
  - Used by bootstrap/readiness/audit/reference workflows.

- `skill_dialogues`
  - Style and lore reference corpus for skill voice lookup.
  - Queried by skill name and dice result where available.

- `inland_empire_memories`
  - Legacy/general vector memory collection.

- `thought_triggers`
  - Legacy compatibility/debug collection.
  - Not canonical runtime truth.

## Thought Activation

Current flow:

```text
runtime truth list_eligible_user_thought_ids
  -> vector user_thought_triggers ranking within candidate IDs
  -> runtime truth get_runtime_thought_payload
  -> turn-scoped thought_activation_event
```

Activation no longer mutates the session inventory as a way to encode "active
this turn". It emits a turn-scoped event and persists activation bookkeeping.

Strict factual/background mode skips thought activation for that turn.

## Provider Fingerprints

Embedding fingerprint is recorded in:

- SQLite `runtime_metadata.embedding_fingerprint`
- Chroma collection metadata key `embedding_fingerprint_json`

When the current provider/model/embedding URL differs from stored metadata,
`/health` reports `runtime_data.status=needs_bootstrap`. The backend still
starts and vector searches still run with the current embedding provider. This
is intentional: mismatch is a readiness warning, not a hard runtime gate.

## Development vs Production

Development runtime:

```text
FastAPI
SQLite
Chroma
Ollama or configured provider JSON
```

Production target:

```text
Hosted FastAPI
Postgres
pgvector
platform OpenRouter trial quota
user-provided provider config after quota
```

The first Postgres foundation artifact lives in
`src/inland_empire/persistence/postgres/001_neon_foundation.sql`, with notes in
`docs/postgres_foundation.md`. It is not wired into startup as a migration, and
it does not rebuild runtime data automatically.

Postgres/pgvector runtime readiness is explicit:

- `scripts/bootstrap_postgres_data.py`
- `scripts/audit_postgres_runtime.py`
- `scripts/compare_storage_parity.py`

These commands require `DATABASE_URL` or `POSTGRES_URL` and do not run on app
startup.

Runtime selection priority:

```text
DATABASE_BACKEND=auto
  -> Postgres + pgvector when configured and reachable
  -> SQLite + Chroma when hosted storage is unavailable
  -> needs_bootstrap readiness when local runtime data is missing/stale
```

Local rebuild remains explicit because bootstrap can call embedding providers
and cost money.

The storage/provider foundation is present, but this repo should not be
described as a ready public service until hosted deployment, quota/rate limits,
auth, data deletion, and cost guardrails are in place.
