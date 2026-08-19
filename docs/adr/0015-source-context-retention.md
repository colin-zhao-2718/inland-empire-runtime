# ADR-0015: Strip precise source location before persistence

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 1

## Context

Adapters may provide network and location metadata to describe the current
situation. The old save path copied the complete source dictionary into both
user and assistant `env_context`, which could silently retain exact IP
addresses or precise coordinates.

## Decision

- `SourceContextPolicy` runs while preparing the turn, before cognitive use or
  durable persistence.
- It recursively removes known IP and coordinate fields, and removes scalar
  strings that are exact IPv4 or IPv6 addresses even under an unknown key.
- Ordinary source metadata and coarse location already derived by an adapter
  may remain. Derivation from IP is outside this runtime and must discard the
  original address.
- The sanitized situation is the only source value passed to
  `AgentSession.observe()` and `_persist_turn()`.

## Consequences

New chat rows cannot retain common precise network/location identifiers through
the normal runtime path. This does not retroactively clean existing data and is
not a general secret scanner; future adapters must still avoid placing secrets
or opaque precise location strings in unrelated fields.
