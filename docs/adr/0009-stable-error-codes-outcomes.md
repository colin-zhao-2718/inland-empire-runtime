# ADR-0009: Stable error codes and typed outcomes

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (2026-08-16 row)

## Context

Best-effort pipelines raised exceptions to the turn-persistence caller, and readiness/vector/seed probes swallowed errors. Callers had no stable, machine-readable way to classify failures.

## Decision

- `src/inland_empire/errors.py` is the leaf taxonomy: an `InlandEmpireError` base with a stable machine `code`.
- Best-effort pipelines report degradation as typed outcomes (`MemoryPipelineOutcome`) instead of raising to the turn-persistence caller.
- Readiness/vector/seed probes log with codes instead of swallowing.
- Retry-by-code classification is deferred as a separate decision.

## Consequences

- Callers match on stable `code` values rather than exception types or message text.
- Probes emit coded logs, so degradations are observable without aborting.
