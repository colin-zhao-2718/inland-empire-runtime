# ADR-0014: Immutable, explainable pre-turn memory snapshot

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 1

## Context

`AgentRuntime` previously assembled chat history, semantic memory, last-turn
intents, and pending thought events itself. Selection was implicit, mutable
dictionaries crossed the runtime boundary, and traces could not explain which
durable memories affected a turn. Response-mode analysis also happened later
inside `AgentSession`, preventing memory selection from sharing that decision.

## Decision

- `MemoryRuntime.prepare_turn()` owns all pre-turn memory and situation reads.
- It returns one frozen `MemoryContextSnapshot` for both ephemeral and saved
  turns and performs no durable writes.
- Existing nodes receive mutable compatibility copies while migration is in
  progress.
- Every selected profile or semantic memory has a canonical id, selection
  reason, score, and estimated token cost in `RecallTrace`.
- Policy `memory-context-v1` uses category item caps, a 1200-token budget, and
  `ceil(ascii_codepoints / 4 + non_ascii_codepoints)` over deterministic
  rendered text.
- `AgentRuntime` computes `ResponseAnalysis` exactly once for managed calls and
  shares it with memory preparation and cognitive execution. Direct session
  callers retain a fallback.
- Post-persist maintenance is invoked through
  `MemoryRuntime.process_persisted_turn()`.

## Consequences

Pre-turn memory is framework-neutral, inspectable, deterministic, and ready for
later episodic retrieval. Compatibility keeps current prompts stable. The v1
selector intentionally preserves category priority; relevance and episodic
retrieval arrive in later phases without changing this contract.
