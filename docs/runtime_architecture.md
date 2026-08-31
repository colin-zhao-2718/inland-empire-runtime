# Runtime Architecture Notes

This document describes the current code, not the future production target.

## Runtime Truth

Call sites import `persistence.runtime_store`, which is local-first: it
explicitly re-exports the focused repositories under
`src/inland_empire/persistence/sqlite/` (no facade layer). The Postgres
backend was removed
(decision 2026-08-14, see [product_direction.md](product_direction.md));
`DATABASE_BACKEND=auto` and `=sqlite` both select SQLite, and `=postgres`
raises. The vector layer is always Chroma.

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
- `memory_candidates`
- `memory_audit_log`
- `current_relational_state`
- `memory_maintenance_jobs`
- `runtime_metadata`

`chat_messages_fts` is a derived external-content FTS5 index over canonical
message content. Triggers maintain new inserts/updates/deletes; migrated history
requires an explicit `scripts/rebuild_conversation_fts.py` or bootstrap rebuild.
Trigram search handles three-plus-code-point queries and a bounded,
persona-scoped canonical `LIKE` path handles shorter CJK terms. Search results
always hydrate `chat_messages` before entering a memory snapshot or tool result.

`thought_definitions` is canonical for game-seeded thought content. Session
loading may repair incomplete runtime thoughts from this table before building
`UserPsyche`.

## Vector Collections

The vector layer is Chroma (local-first).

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

## Research Resonance

Separate from runtime activation, and with its own runtime-truth boundary:

```text
runtime truth list_researching_user_thought_ids (state = researching)
  -> deterministic trigger-semantics match within candidates
  -> runtime truth get_runtime_thought_payload
  -> threshold hit = fixed +1 -> advance_thought_research effect
```

- Only the single best-matching researching thought advances per turn
  (most distinct trigger hits; ties resolve to recency order).
- `advance_thought_research` is an atomic effect: progress update +
  internalization + pending event creation happen in one transaction
  (`thought_internalization_events` table). There is no separate
  internalization effect.
- The applied-effect idempotency marker (`runtime_metadata.applied_effect:*`)
  is **claimed first** inside the SAME transaction as the effect: only the
  transaction that wins the claim may apply, and a rollback rolls the claim
  back too (`INSERT OR IGNORE` + rowcount under `BEGIN IMMEDIATE`). The
  applier no longer writes markers separately.
- Single writer: snapshots (`update_user_thoughts`/`sync_user_thought_runtime_payloads`)
  may insert new rows but never overwrite an existing row's
  `progress`/`state`/`is_activatable`.
- Pending events are hydrated at the next `observe()` turn (surfaced on
  `ObservationResult.internalization_events`) and acknowledged only when that
  turn is persisted; ephemeral turns display but never consume them. The
  `AgentRuntime` save path persists the full turn (messages, psyche snapshot,
  skill usage, memory pipeline) before acknowledging surfaced events.
- `AgentRuntime.observe()` asks `MemoryRuntime.prepare_turn()` for one immutable
  context snapshot on EVERY turn (chat history, memory context, last-turn
  intents, pending events, situation, and recall trace). Reading is independent
  of the save policy; only writes and event consumption are save-gated.
- The turn-scoped resonance event is declared in `AgentState` and surfaced on
  `ObservationResult.thought_research_resonance_event`.
- The graph state declares `effect_intents` as an accumulated channel —
  undeclared keys are dropped by the StateGraph schema, which silently broke
  effect delivery before this channel existed.

## Cross-Day Internalization Events

The pending event created atomically by `advance_thought_research` is the
return hook (docs/product_direction.md §7.2):

- `AgentRuntime.observe()` hydrates pending events at turn start and passes up
  to `INTERNALIZATION_SURFACE_LIMIT = 3` into the turn state
  (`pending_internalization_events`); the narrative and skill prompts render
  them as a voice-register 【最近沉淀的思维】 block so the voices react.
- Surfaced events are acknowledged only when that turn is **persisted AND not
  safety-short-circuited** — a crisis turn bypasses the prompts, so its
  surfaced events stay pending for the next normal turn. Ephemeral turns
  display but never consume.
- `ObservationResult.internalization_events` carries the surfaced batch for
  adapters.

## State Schema Parity

The carry-forward plumbing has a single source of truth
(docs/product_direction.md §7.5):

- `cognitive/contracts.CARRY_FORWARD_FIELDS` is the authoritative list of fields that
  nodes set once and later nodes must not lose.
- `schemas/state.validate_carry_forward_schema_parity()` returns any carry
  field missing from `AgentState` (TypedDict) or `InitialAgentState`
  (pydantic); a test fails on non-empty results, so a new carry field cannot
  be silently dropped by LangGraph or never seeded.
- the shared `CognitiveRunAccumulator` iterates `CARRY_FORWARD_FIELDS`, not a
  pipeline-specific hand-maintained copy.

## Cognitive Pipeline Seam

`AgentSession` depends on the framework-neutral `CognitivePipeline` protocol.
The production default is `LangGraphPipeline`, which privately owns the
compiled graph and adapts graph updates into `CognitiveRunResult` through the
shared `CognitiveRunAccumulator`. `AgentSession` and psyche domain models expose
no compiled graph types.

`PlainPythonPipeline` runs the same nodes, framework-neutral routing functions,
tool registry, and accumulator with explicit Python control flow. Set the
validated development option `COGNITIVE_PIPELINE_ENGINE=plain` to exercise it;
the default remains `langgraph` under ADR-0020. The selected engine is visible
in turn traces and `ie status`.

LangGraph imports are restricted to the adapter and the transitional
`core/graph.py` builder. A source-boundary test enforces this. LangGraph remains
the default after the completed parity spike because ADR-0020 requires broader
real-provider evidence before a switch or removal.

## Memory Runtime Seam

`DefaultMemoryRuntime` owns pre-turn history, semantic-memory, pending-event,
source, and time hydration. It returns a frozen `MemoryContextSnapshot`, then
compatibility adapters produce the mutable dictionaries consumed by existing
prompts and nodes. Selected semantic memories carry canonical ids, reasons,
scores, and deterministic token estimates in `RecallTrace`; the policy uses
`ceil(ascii_codepoints / 4 + non_ascii_codepoints)` plus explicit item caps.

`AgentRuntime` computes `ResponseAnalysis` once and shares the same object with
memory preparation and `AgentSession`. Direct `AgentSession` callers may omit
it and retain the legacy local-analysis behavior. After message persistence,
`MemoryRuntime.process_persisted_turn()` owns the best-effort maintenance call.

`SourceContextPolicy` recursively strips precise coordinate fields and exact
IPv4/IPv6 scalar values before source metadata enters either cognitive state or
durable `chat_messages.env_context`. Non-sensitive adapter metadata and an
already-derived coarse city remain available.

Explicit references to older conversations can add bounded episodes to the
immutable pre-turn snapshot. Investigative turns may instead call the registered
`conversation_recall` tool; those results are separately fenced as historical,
untrusted context and traced under `turn_trace.memory.dynamic_recalls` without
mutating the snapshot.

Post-persist extraction writes through governed candidates. Explicit supported
facts commit, inferred/provisional claims wait for review, high-risk or wrongly
attributed claims are discarded, and transient claims enter TTL-scoped
`current_relational_state`. `MemoryControlService` owns user inspection,
approval, rejection, correction, retraction, forgetting, and current-state
clearing. Canonical memory and evidence remain inspectable even when unsafe
prompt-like text is redacted from the model-visible snapshot projection.

Saved turns commit the user message, assistant message, and one idempotent
`memory_maintenance_jobs` row atomically. The visible response path does not run
memory extraction. `scripts/run_memory_maintenance.py` claims leased jobs,
preserves per-persona message order, retries with bounded exponential backoff,
recovers expired leases after restart, and dead-letters exhausted jobs. LLM
operation timeouts plus the worker budget bound provider work. CLI status and
runtime readiness expose queue health.

## Skill Stats Snapshot

`UserPsyche.skill_stats` (dict of skill → `UserSkillStats`) is populated from
storage; `ObservationResult.user_psyche_snapshot.skill_stats` carries real
counters (docs/product_direction.md §7.4). `AgentRuntime` refreshes the
snapshot after persisting a turn, so the returned result reflects the counters
written this turn.

## Demo Persona & Reference Experience

`ie demo` seeds an ownership-guarded persona (`demo`) with original thoughts in
the three lifecycle states, a memory history, and real skill stats, then runs a
scripted three-day tour (day 1 resonance +1, day 2 internalization + pending
event, day 3 surface + ack) with the LLM nodes stubbed — zero real model
calls. `DemoPersonaOwnershipError` prevents adopting/resetting an unrelated
user named "demo"; `reset_demo_state` only touches demo-owned personas.

## Clean-Room Voice Pack

The default experience ships with an original 24-skill voice pack
(`src/inland_empire/lore/data/original_voice_pack.json`, packaged with the
wheel via `package-data`, loaded through `importlib.resources`). The
third-party Disco Elysium corpus (`data/source_data/skill_dialogues.json`,
thought images) is optional user-imported material; `scripts/export_original_corpus.py`
moves it out of the distributable tree and purges its derived Chroma lore
collection — fail-closed (aborts before moving anything if any step fails).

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
stdlib http.server (ie gui / ie serve)
SQLite
Chroma
Ollama or configured provider JSON
```

There is no hosted production target: the runtime is local-first by design
(Postgres backend removed). A future hosted/multi-user deployment would be a
new decision, not a migration of this codebase. Local rebuild remains explicit
because bootstrap can call embedding providers and cost money.
