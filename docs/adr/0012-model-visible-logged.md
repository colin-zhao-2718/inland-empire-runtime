# ADR-0012: Model-visible ⟺ logged is a tested invariant

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (this-session decision — see table)

## Context

The runtime logs every LLM call to a trace log, but nothing proved the log is
complete. A request that reaches a provider without being reconstructable from
the log makes debugging and audit impossible.

## Decision

- `tests/test_model_visible_logged.py` pins the invariant at the chat transport
  seam: the HTTP body actually sent to the provider (ground truth of
  "model-visible") must equal the messages in the emitted `chat_request` trace
  record.
- The invariant test targets the transport seam because every node's LLM call
  routes through it; extending the invariant to other seams (tools, embeddings)
  follows the same pattern.

## Consequences

- Observability is falsifiable: a future change that drops or transforms
  logged payloads fails the suite instead of silently eroding the log.
- The test must not be weakened to pass refactors — if the log format changes,
  update the test to keep the equivalence check, not to loosen it.
