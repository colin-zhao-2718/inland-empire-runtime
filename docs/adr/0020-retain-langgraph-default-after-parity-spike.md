# ADR-0020: Retain LangGraph default after plain-pipeline parity spike

- Status: accepted
- Date: 2026-08-20
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 5

## Context

The runtime now isolates cognitive execution behind `CognitivePipeline` and no
durability depends on LangGraph. Phase 5 implemented an explicit Python engine
over the same domain nodes, routing decisions, tools, and accumulator. The spike
had to determine whether parity alone justified changing the production default.

## Evidence

- Six deterministic routes pass structural parity: crisis, expressive,
  investigative solve, replan-then-solve, evidence fallback, and validation
  failure.
- Response, carry-forward fields, monologues, effects and their order, active
  and resonated skills, thought evolution id, and turn trace match.
- The offline reference demo runs under both engines with provider calls guarded.
- LangGraph imports remain confined to its adapter and transitional graph
  manifest. Concrete engines are lazy-loaded by a validated factory.
- The plain implementation is 138 lines; the current LangGraph manifest plus
  adapter is 197 lines. Removing LangGraph could reduce dependency and schema
  machinery, but would still require migration of production fixtures and
  real-provider soak evidence.

## Decision

- Keep `LangGraphPipeline` as the default.
- Keep `PlainPythonPipeline` as an explicit development/parity engine selected
  by validated `COGNITIVE_PIPELINE_ENGINE=plain`.
- Both engines reuse framework-neutral routing and `CognitiveRunAccumulator`;
  neither may fork node business logic.
- Expose the selected engine in turn traces and CLI status.
- Do not remove LangGraph or switch the default until the plain engine passes
  broader dual-engine integration fixtures and real-provider soak/latency
  comparison. That change requires another ADR.

## Consequences

The project has demonstrated credible exit readiness without turning the spike
into an unearned migration. Maintaining two manifests has a temporary cost.
Parity tests and shared routing reduce drift, while the default remains stable
for current users.
