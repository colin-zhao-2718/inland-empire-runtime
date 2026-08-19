# ADR-0018: Keep current relational state separate and expiring

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 3

## Context

Short-lived state such as interview anxiety, a current concern, or a temporary
conversation boundary can improve continuity. Storing it as a durable profile
fact risks turning one difficult evening into a permanent personality claim.

## Decision

- `current_relational_state` is canonical SQLite runtime truth for temporary
  relational context.
- Every row has a bounded scope, `observed_at`, `valid_until`, confidence,
  evidence ids, and an explicit promotion flag. Turn, conversation, day, and
  week scopes map to fixed TTLs.
- Expiry is passive and deterministic: expired or cleared rows are excluded
  from `MemoryContextSnapshot`; elapsed time never promotes a row.
- Current state has its own snapshot field, item cap, token budget participation,
  trace identity, and prompt label. It is never collapsed into base profile.
- Users may list or clear current state independently from durable memory.
- Persistent memory and recalled episodes are scanned before prompt projection.
  Prompt-like instructions, hidden Unicode format characters, and unsafe control
  characters are redacted only in the model-visible projection; canonical text
  remains available for inspection and deletion.

## Consequences

The agent can carry near-term context without silently creating stable traits.
Expired rows remain inspectable until explicit cleanup, while prompt selection
stays bounded. Security redaction is defense in depth and does not replace
subject attribution or typed write policy.
