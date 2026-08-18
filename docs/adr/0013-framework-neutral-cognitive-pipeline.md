# ADR-0013: Framework-neutral cognitive pipeline seam

- Status: accepted
- Date: 2026-08-18
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 0

## Context

`AgentSession` directly owned a LangGraph `CompiledStateGraph`, and an unused
`UserSession` domain model also carried the compiled type. Framework-specific
reducer and carry-forward behavior had already caused one silent effect-loss
incident. Durable lifecycle ownership nevertheless lives in `AgentRuntime`,
SQLite repositories, and `EffectApplier`, not in a LangGraph checkpointer.

The current graph remains useful for safety routing, expressive/investigative
branches, and bounded replanning. Removing it before behavioral parity would be
an unjustified rewrite.

## Decision

- `AgentSession` depends on the framework-neutral `CognitivePipeline` protocol.
- `LangGraphPipeline` remains the default implementation and privately owns the
  compiled graph.
- `CognitiveRunAccumulator` owns shared carry-forward, list-accumulator,
  monologue, effect, response, and trace merge semantics.
- `CARRY_FORWARD_FIELDS` lives in `cognitive/contracts.py`, not the LangGraph
  state module.
- The unused LangGraph-typed `UserSession` model is removed.
- LangGraph imports are restricted to `cognitive/pipelines/langgraph.py` and the
  transitional `core/graph.py` builder, enforced by a source-boundary test.
- Switching the default engine or removing LangGraph requires a later ADR after
  deterministic parity evidence.

## Consequences

- `AgentSession.observe()` and `ObservationResult` retain their behavior while
  no longer exposing a compiled graph.
- Tests inject pipeline implementations instead of monkeypatching graph
  internals.
- A future plain-Python pipeline can reuse the same nodes and merge contract.
- LangGraph remains an installed dependency and the production default for now.
