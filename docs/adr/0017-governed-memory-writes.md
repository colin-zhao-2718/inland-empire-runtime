# ADR-0017: Govern semantic memory writes through typed candidates

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 3

## Context

Model-assisted extraction previously merged every allowed candidate directly
into canonical `user_memories`. That made high-confidence inference durable
without a review boundary and left no durable record of discarded, approved, or
rejected proposals. User corrections were indistinguishable from ordinary facts
with a higher confidence score.

## Decision

- Post-persist extraction stages every proposal in `memory_candidates` before
  canonical mutation.
- The extractor supplies constrained semantic labels: durability, subject,
  sensitivity, generalization risk, candidate kind, and proposed action.
- A deterministic policy maps those labels and evidence shape to commit,
  pending review, transient state, or discard.
- Explicit supported facts auto-commit. Multi-turn inference and provisional or
  medium-risk claims require review. Third-party/quoted attribution, high-risk
  generalization, diagnosis-like inference, credentials, and secrets are
  discarded by policy.
- Explicit correction or interaction boundary has highest priority. An
  unambiguous correction commits and preserves superseded history; ambiguous
  targets require review.
- Approval and canonical merge share one SQLite transaction. Decisions and
  user controls append `memory_audit_log` records.
- `MemoryControlService` exposes pending, approve, reject, inspect, explain,
  correct, retract, forget, and erase operations without exposing repository
  internals to adapters.
- The existing low-level `merge_user_memory_candidates()` remains a canonical
  merge primitive for compatibility and focused repository tests; normal
  extraction does not bypass candidate governance.

## Consequences

Rejected or pending proposals cannot affect prompt context. Inferred memory is
reviewable with evidence and survives restart. Candidate/audit storage adds
local data and policy complexity, but decisions become explainable and user
correctable.
