# ADR-0019: Durable, leased memory-maintenance jobs

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 4

## Context

Post-persist memory extraction can invoke an auxiliary model and previously ran
inside the user-visible save path. A slow provider delayed the response, while
moving the call to a bare daemon thread would lose eligible work on process
exit. Persisting messages and enqueueing work in separate transactions also
left a crash window where a completed turn had no maintenance job.

## Decision

- A saved user message, assistant message, and `memory_maintenance_jobs` row are
  committed in one SQLite transaction.
- The visible `AgentRuntime` path performs only that bounded local transaction;
  it never runs extraction or provider synchronization.
- Jobs are idempotent by canonical user message id and carry source metadata,
  attempt count, availability, lease, stable errors, and result telemetry.
- Workers claim under `BEGIN IMMEDIATE`. Only the earliest unfinished user
  message for one persona is eligible, while different personas may be claimed
  concurrently.
- A running job owns a lease longer than its configured execution timeout.
  Expired leases return to retry state so a new process can recover them.
- Failures use bounded exponential backoff and become `dead` after the configured
  maximum attempts. Dead work no longer blocks later turns for that persona.
- On supported Unix main-thread workers, `ITIMER_REAL` enforces the overall job
  budget in addition to existing LLM HTTP/operation timeouts. Other embedding
  contexts retain provider-level timeouts.
- `scripts/run_memory_maintenance.py` drains ready work. CLI status and runtime
  readiness expose pending, retry, dead, and stale-running state.

## Consequences

Provider latency and failure no longer delay a saved response, and process
restart cannot silently lose the extraction window. Operators must run the
worker explicitly or supervise it as a separate process. SQLite remains the
single durable queue; no external broker is required for the local-first
runtime.
