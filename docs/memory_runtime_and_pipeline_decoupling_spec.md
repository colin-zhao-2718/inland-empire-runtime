# Memory Runtime and Cognitive Pipeline Decoupling Spec

- Status: accepted — implementation in progress
- Date: 2026-08-18
- Owners: runtime, persistence, memory, cognitive pipeline
- Related decisions: ADR-0001, ADR-0002, ADR-0003, ADR-0005, ADR-0007,
  ADR-0009, ADR-0013, ADR-0014, ADR-0015, ADR-0016, ADR-0017, ADR-0018,
  ADR-0019, ADR-0020;
  postmortem 0001
- Implementation: Phases 0–5 completed 2026-08-20; LangGraph retained as default

## 1. Summary

Inland Empire's most reusable capability is not a particular prompt, graph, or
vector store. It is the conversion of longitudinal interaction into controlled,
explainable user context:

- recent conversation provides short-term continuity;
- durable facts preserve user preferences and life context;
- source, time, and environment metadata describe the current situation;
- skill usage records behavioral history;
- thoughts turn repeated experience into evolving narrative state;
- pending internalization events carry state changes across days;
- retrieval decides which of these memories should affect the current turn.

This spec strengthens that system by adopting selected operational lessons from
Hermes Agent: bounded hot context, on-demand full-text session recall, explicit
memory-write policy, anchored episode recovery, failure-isolated provider
lifecycles, and visible recall provenance.

In parallel, it makes the cognitive pipeline independent of LangGraph. LangGraph
remains the default implementation during the work. The goal is to stop exposing
LangGraph types and state semantics across domain boundaries, then prove that a
plain-Python pipeline can satisfy the same contract before any removal decision.

The two tracks reinforce each other: memory must be a framework-independent
runtime capability, and the cognitive engine must consume a prepared memory
snapshot rather than knowing how memory was stored or retrieved.

## 2. Problem statement

### 2.1 Memory is structured but not yet a complete runtime

The current repository already has stronger structured fact memory than a flat
`MEMORY.md`-style store:

- `user_memories` distinguishes slots from entries;
- memories carry source type, confidence, freshness, status, and validity;
- `user_memory_evidence` links memories to durable message ids;
- superseded slot values remain available as history;
- checkpoints make extraction incremental;
- thought progress and internalization have a separate, atomic lifecycle.

However, the system has operational gaps:

1. Recent history is hydrated with a fixed limit; older conversations are not
   searchable on demand.
2. Fact extraction compresses history into semantic facts but cannot recover the
   episode, wording, internal voices, source metadata, or resolution around a
   past event.
3. High-confidence inference can be written without a user-facing pending or
   correction workflow.
4. Memory extraction runs on the persisted-turn path and may add latency even
   though it is best-effort.
5. Memory context is compacted by fixed list order rather than a documented
   relevance, freshness, and token-budget policy.
6. Recall is not visible enough to users or traces: it is difficult to answer
   which memories affected a response and why.
7. Recalled or source-provided text is prompt input and needs an explicit
   untrusted-data boundary.
8. Environment metadata such as IP-derived location has no explicit retention,
   sensitivity, or promotion-to-memory policy.

### 2.2 LangGraph is useful but leaks into domain state

The current graph expresses meaningful control flow: safety short-circuiting,
expressive versus investigative routing, and bounded replanning. It should not
be removed merely to reduce a dependency.

At the same time, the runtime does not use LangGraph checkpointing as its source
of durability. `AgentRuntime`, SQLite repositories, and `EffectApplier` own the
durable lifecycle. LangGraph-specific state behavior has imposed costs:

- `InitialAgentState` and graph state need schema coordination;
- reducer channels are graph-specific;
- carry-forward fields require explicit parity protection;
- undeclared keys were previously dropped silently, losing effect delivery;
- `AgentSession` stores a `CompiledStateGraph` directly;
- the unused legacy `UserSession` model in `core/psyche_model.py` also declares
  an `agent_graph` field typed as `CompiledStateGraph`, leaking the framework
  into a domain module;
- domain nodes and orchestration are harder to execute without LangGraph.

LangGraph should therefore become one adapter implementing a framework-neutral
cognitive pipeline contract.

## 3. Goals

### 3.1 Memory goals

1. Treat memory as a lifecycle: capture, classify, stage, commit, retrieve,
   apply, reaffirm, supersede, retract, expire, and audit.
2. Separate episodic history, semantic facts, derived narrative state,
   procedural statistics, and situational context.
3. Add local FTS5 conversation recall while preserving `chat_messages` as the
   source of truth.
4. Build one immutable, explainable pre-turn `MemoryContextSnapshot` per observe
   turn, with a separate bounded tool channel for recall discovered mid-turn.
5. Make inferred and sensitive memory writes reviewable.
6. Keep best-effort memory work from blocking or invalidating a durable turn.
7. Make all derived indexes rebuildable and non-authoritative.
8. Preserve local-first SQLite + Chroma support and explicit rebuild behavior.
9. Distinguish stable user facts from short-lived relational or emotional state,
   so one conversation cannot silently harden into a permanent user model.
10. Treat explicit user corrections and interaction boundaries as the
    highest-priority memory updates.
11. Make durable memory inspectable, correctable, retractable, and deletable by
    the user, with evidence and history preserved until deletion.

### 3.2 Pipeline goals

1. Keep `AgentRuntime.observe()` as the adapter-facing orchestration seam.
2. Keep `AgentSession.observe()` and `ObservationResult` behavior compatible.
3. Introduce a framework-neutral `CognitivePipeline` contract.
4. Move LangGraph construction, reducers, and schema compatibility into a
   LangGraph adapter package.
5. Allow the existing nodes to run under a plain-Python orchestrator.
6. Prove behavioral parity before changing the default engine.
7. Allow memory components to be imported and tested without importing
   LangGraph.

## 4. Non-goals

- Replacing LangGraph in the first implementation phase.
- Adopting Hermes Agent as Inland Empire's inner runtime.
- Copying Hermes' `MEMORY.md` / `USER.md` files as runtime truth.
- Freezing all turn context for an entire conversation merely to pursue prompt
  prefix caching. Stable and dynamic context have different update semantics.
- Removing or reducing the skill system. Skills are a core cognitive and
  narrative capability in Inland Empire, not imported procedural-agent baggage.
- Making Chroma, FTS5, or an external memory provider authoritative.
- Adding a hosted Postgres backend.
- Automatically rebuilding embeddings or derived indexes at app startup.
- Turning thought progress into an LLM-curated or background-maintained value.
- Persisting precise IP-derived location as user memory by default.
- Implementing hot-context summarization or database compaction before episodic
  search and snapshot budgeting demonstrate a concrete need. Canonical history
  stays searchable; a later ADR may add recoverable compaction.
- Building a general-purpose tool agent, message gateway, or scheduler.
- Preserving byte-for-byte model prose across different model providers. Engine
  parity is evaluated with deterministic/stubbed nodes and structural contracts.

## 5. Memory model and ownership

The term "memory" is split into seven categories. They have different writers,
retention rules, and retrieval paths.

| Category | Runtime truth | Purpose | Default retention |
|---|---|---|---|
| Recent conversation | `chat_messages` | Immediate continuity | Durable on saved turns |
| Episodic memory | `chat_messages` + FTS index | Recover past events and wording | Durable; index rebuildable |
| Semantic/profile memory | `user_memories` + evidence | Preferences, identity slots, life context | Versioned until retracted/deleted |
| Current relational state | dedicated `current_relational_state` rows | Short-lived mood, active concern, conversational boundary, unfinished topic | TTL-scoped; expires unless explicitly promoted |
| Narrative state | `user_thoughts` + internalization events | Evolving thought lifecycle | Domain lifecycle rules |
| Procedural/behavioral state | `user_skills` statistics | Voice activation and resonance history | Durable counters |
| Situational context | transient adapter input + sanitized `env_context` subset | Current time, source, coarse location | Raw context is turn-scoped; only policy-approved fields are durable |

Stable profile and current relational state must never be collapsed into one
undifferentiated summary. "The user prefers concise answers" may be a durable
interaction preference after explicit correction; "the user wants a short
answer right now" is turn- or session-scoped. "The user is grieving today" is
not evidence that grief is a stable personality trait.

Current relational state carries at minimum `observed_at`, `valid_until`,
`scope` (`turn`, `conversation`, `day`, or `week`), confidence, evidence ids,
and `promotable_to_durable`. Expiry is the default. Promotion requires an
explicit statement, repeated evidence under policy, or user approval; elapsed
time alone never promotes it.

### 5.1 Source-of-truth rule

Every retrieval flow must preserve the existing boundary:

```text
runtime truth eligibility
  -> rank/search within eligible ids
  -> runtime truth hydrate
  -> turn-scoped context snapshot
```

For conversation recall, `chat_messages` is runtime truth and FTS5 is the
search index. For thought activation, SQLite eligibility and payloads remain
runtime truth and Chroma remains the ranking index.

### 5.2 Single-writer rules

- Thought `progress`, `state`, and `is_activatable` remain owned exclusively by
  `advance_thought_research`.
- Semantic memory mutations go through a memory repository operation that
  writes the memory row, evidence, status history, and audit record in one
  transaction where applicable.
- Index maintenance never mutates canonical memory or thought state.
- `AgentSession.observe()` and every cognitive pipeline implementation remain
  free of durable writes.

## 6. Target architecture

```mermaid
flowchart TD
    A["Adapters: CLI / GUI / HTTP / future MCP"] --> RT["AgentRuntime.observe"]
    RT --> RA["ResponseAnalysis: compute once"]
    RA --> MR["MemoryRuntime.prepare_turn"]

    DB[("SQLite runtime truth")] --> MR
    FTS[("FTS5 conversation index")] --> MR
    CH[("Chroma ranking indexes")] --> MR
    MR --> SNAP["Immutable MemoryContextSnapshot"]

    RT --> AS["AgentSession.observe"]
    RA --> AS
    SNAP --> AS
    AS --> CP["CognitivePipeline protocol"]
    CP --> LG["LangGraphPipeline adapter"]
    CP --> PY["PlainPythonPipeline parity implementation"]
    CP --> DYN["Mid-turn conversation_recall tool"]
    FTS --> DYN
    DB --> DYN
    DYN --> CP

    LG --> OR["ObservationResult + EffectIntents"]
    PY --> OR
    OR --> RT

    RT -->|"save policy = save"| PERSIST["Persist turn + apply effects"]
    PERSIST --> DB
    PERSIST --> MP["Memory maintenance pipeline"]
    MP --> CAND["Memory candidates + write policy"]
    CAND -->|"auto commit"| DB
    CAND -->|"review required"| PENDING[("Pending memory writes")]
    PENDING -->|"approve / reject"| DB
```

The two optional pipeline implementations never run in the same production
turn. The plain implementation exists first as a parity test target. The
pre-turn snapshot is immutable; a mid-turn recall result is a bounded tool
result and never mutates or retroactively rebuilds that snapshot.

## 7. Framework-neutral contracts

Names below are proposed. Exact modules may change, but ownership must not.
`MemoryContextSnapshot`, `RecalledEpisode`, `ProfileMemory`, `SemanticMemory`,
`ThoughtContext`, `SituationContext`, `RecallTrace`, `CognitiveState`,
`StatePatch`, and `CognitiveRunResult` are all new types. Their first landing may
use validated dictionary compatibility adapters, but the contracts must not
remain permanently untyped.

### 7.1 Memory context snapshot

```python
@dataclass(frozen=True)
class MemoryContextSnapshot:
    recent_history: tuple[ChatHistoryEntry, ...]
    recalled_episodes: tuple[RecalledEpisode, ...]
    profile_slots: tuple[ProfileMemory, ...]
    memory_entries: tuple[SemanticMemory, ...]
    current_state: tuple[TransientStateMemory, ...]
    thought_context: tuple[ThoughtContext, ...]
    pending_events: tuple[InternalizationEvent, ...]
    skill_stats: Mapping[str, SkillStats]
    situation: SituationContext
    recall_trace: RecallTrace
```

Requirements:

- Built once for every `AgentRuntime.observe()` call, regardless of save policy.
- Immutable for the duration of the turn.
- Contains only recall that can be selected before cognitive execution: recent
  history, explicit-reference retrieval, deterministic entity/topic retrieval,
  semantic memory, thought context, and pending events.
- Contains only hydrated runtime-truth rows, never raw index metadata as truth.
- Records why each recalled item was selected.
- Carries a deterministic token/item budget.
- Keeps stable base-profile facts and TTL-scoped current state in separate
  fields and budget categories.
- Is serializable into the existing initial cognitive state without requiring
  LangGraph.

The existing `user_memory_context` dictionary remains accepted during migration.
An adapter converts it to/from the typed snapshot until callers are updated.
`current_state` is a Phase 3 additive contract: Phase 1 snapshots remain valid
with it empty/absent through the compatibility adapter until the canonical
TTL-backed store exists.
Recall requested or discovered after cognitive execution begins uses the
mid-turn tool channel defined in section 8.2. Tool results are separately
fenced, budgeted, and traced; they do not mutate the snapshot.

### 7.2 Memory runtime

```python
class MemoryRuntime(Protocol):
    def prepare_turn(
        self,
        persona_id: str,
        content: str,
        *,
        source: Mapping[str, Any],
        now: datetime,
        response_analysis: ResponseAnalysis,
    ) -> MemoryContextSnapshot: ...

    def process_persisted_turn(
        self,
        persona_id: str,
        user_message_id: int,
        assistant_message_id: int,
        *,
        source: Mapping[str, Any],
    ) -> MemoryPipelineOutcome: ...
```

`AgentRuntime` owns calls to this interface. Cognitive nodes may consume the
snapshot but may not call repositories or providers directly.

### 7.3 Response-analysis ordering

`MemoryRuntime.prepare_turn()` needs to know whether a turn is expressive or
investigative, while `analyze_response_mode()` currently runs inside
`AgentSession.observe()`. The target ordering is explicit:

```text
AgentRuntime.observe(content)
  -> analyze_response_mode(content) exactly once
  -> MemoryRuntime.prepare_turn(..., response_analysis=result)
  -> AgentSession.observe(..., response_analysis=result)
```

`AgentSession.observe()` gains an optional prepared `response_analysis`
argument. Direct/legacy callers that omit it retain the current behavior and
compute the analysis internally. The analysis remains framework-neutral and is
never recomputed independently by a memory provider.

### 7.4 Cognitive pipeline

```python
class CognitivePipeline(Protocol):
    async def run(self, initial_state: CognitiveState) -> CognitiveRunResult: ...
```

`CognitiveRunResult` carries the final state plus accumulated monologues and
effect intents. `AgentSession.observe()` remains responsible for mapping that
result into `ObservationResult`.

The protocol must not expose:

- `CompiledStateGraph`;
- LangGraph reducer annotations;
- LangGraph checkpointer types;
- graph-specific stream event objects.

### 7.5 Node contract

Nodes should converge on a plain contract:

```python
Node = Callable[[CognitiveState, NodeContext], Awaitable[StatePatch]]
```

`NodeContext` contains injected dependencies such as psyche, thought cabinet,
tool registry, and trace sink. `StatePatch` explicitly distinguishes replacement
fields from accumulator fields. The distinction must be enforced by shared code,
not by each engine implementing different merge semantics.

## 8. Episodic conversation recall

### 8.1 FTS5 index

Add a rebuildable FTS5 index over saved `chat_messages`. At minimum it indexes:

- message content;
- user/persona id as an unindexed filter field;
- role as an unindexed filter field;
- message id / rowid for canonical hydration.

Phase 2 indexes `chat_messages.content` only. It does not index the JSON literal
stored in `internal_monologues`; canonical window hydration still returns the
monologues. If monologue search later proves valuable, message persistence must
write a separate deterministic plain-text search projection instead of asking an
FTS trigger to parse arbitrary JSON.

Use an external-content FTS5 table keyed by `chat_messages.id`, maintained with
SQLite `INSERT`, `UPDATE`, and `DELETE` triggers in the same transaction as the
canonical row. This makes index maintenance atomic with message changes. Bulk
backfill remains explicit.

#### 8.1.1 CJK tokenizer strategy

Chinese recall is a first-class requirement. The default `unicode61` tokenizer
does not provide useful word segmentation for unspaced Chinese text. Phase 2
therefore:

1. uses SQLite's built-in `trigram` tokenizer when the runtime capability probe
   confirms it is available;
2. uses a persona-scoped, bounded canonical `LIKE` fallback for normalized CJK
   queries shorter than three Unicode code points, because trigram cannot match
   common two-character terms such as "杭州" or "项目";
3. benchmarks recall with two-character terms, longer phrases, punctuation,
   mixed Chinese/English text, and exact anchors;
4. considers an application-managed or native bigram tokenizer only if the
   benchmark misses the agreed recall threshold. A native extension adds a
   packaging/build-chain cost and is not the default.

Tokenizer availability and selected strategy are included in readiness output
and the index fingerprint.

Required operations:

```python
search_conversations(persona_id, query, *, roles=None, limit=3)
get_conversation_window(persona_id, anchor_message_id, *, before=5, after=5)
read_conversation(persona_id, conversation_id)
list_recent_conversations(persona_id, *, limit=10)
```

The current schema does not have a conversation/session id. Phase 2 may treat a
persona's contiguous history as one stream and use message windows. A later
schema may add stable `conversation_id` values if the GUI introduces explicit
new-session boundaries. FTS work must not invent unreliable sessions from time
gaps alone. Phase 2 therefore lands `search_conversations()` and
`get_conversation_window()`; `read_conversation()` and
`list_recent_conversations()` remain target operations gated on stable
conversation identity rather than pretending message windows are sessions.

### 8.2 Retrieval policy

Episodic recall is on-demand, not injected into every turn. It has two channels:

1. **Pre-turn recall.** `MemoryRuntime.prepare_turn()` may retrieve episodes for
   signals available before cognitive execution, such as explicit phrases
   ("上次", "你还记得") or deterministic entity/topic matches. Hydrated results
   enter the immutable snapshot.
2. **Mid-turn recall.** A future `conversation_recall` tool handles needs that
   arise during planning, routing, or model/tool execution. Its bounded result is
   appended as an ordinary tool result labeled as historical/untrusted context.
   It is added to `turn_trace.memory.dynamic_recalls` and never mutates the
   pre-turn snapshot.

Trigger examples:

- explicit references: "上次", "之前我们聊过", "你还记得";
- entities/topics that match durable memories but require episode details;
- a thought or memory whose evidence window is requested for narrative recall;
- explicit mid-turn `conversation_recall` tool calls.

Retrieval results are bounded and include:

- anchor message id;
- surrounding messages;
- timestamp and stored source metadata;
- match reason and score;
- canonical evidence links;
- a flag stating that the content is historical context, not current-world
  evidence.

### 8.3 Rebuild behavior

- New, updated, and deleted saved messages update the FTS external-content index
  through SQLite triggers in the canonical message transaction.
- Missing or mismatched indexes report degraded readiness.
- Bulk backfill/rebuild is an explicit command or bootstrap action.
- Startup must not silently perform a full rebuild.
- Deleting user history deletes its derived index rows through the same trigger
  path; a repair command handles detected drift.

## 9. Semantic memory write policy

### 9.1 Candidate lifecycle

Introduce an explicit candidate stage between extraction and canonical memory:

```text
extracted -> committed (auto-commit policy)
          -> pending_review -> committed (approved decision)
                            -> rejected
          -> discarded_by_policy
          -> failed
```

`approved` is an audit decision, not a long-lived candidate status: approval and
canonical commit happen in one transaction. If a future remote provider requires
delayed delivery, that provider gets a separate delivery/job state rather than
overloading the semantic candidate lifecycle.

Candidate records carry:

- candidate id and persona id;
- proposed memory class, slot/topic, value, and detail;
- source type and confidence;
- supporting message ids and excerpts;
- source/environment classification;
- sensitivity classification;
- extraction mode and model/provider fingerprint;
- proposed action: add, reaffirm, supersede, retract;
- durability: transient, provisional, or durable;
- subject: user, third party, quoted content, or unknown;
- generalization risk: low, medium, or high;
- optional TTL/scope when the candidate represents current relational state;
- status, decision actor, reason, and timestamps.

### 9.2 Correction and anti-generalization policy

Candidate priority is:

```text
explicit user correction or boundary
  > explicit request to remember
  > supported explicit fact
  > reviewed multi-turn inference
  > single-turn interpretation
```

An explicit correction is a distinct candidate type, not an ordinary fact with
a higher confidence score. It may immediately supersede the corrected slot or
interaction preference, while preserving the old value, evidence, and
correction event. Examples include preferred form of address, response length,
topics the user does not want discussed, and corrections to location or life
facts.

Extraction may use an LLM to classify `subject`, `sensitivity`, `durability`,
and `generalization_risk` into the constrained candidate schema. The
deterministic policy gate then rejects, stages, or keeps transient any candidate
that:

- turns a one-time emotion or request into a stable personality claim;
- interprets silence or delayed response as a relationship attitude;
- converts a single situational preference into a permanent rule;
- presents model inference as an explicit user statement;
- preserves a resolved temporary problem as current state;
- attributes quoted, pasted, fictional, or third-party content to the user;
- promotes current or IP-derived location into a home/residence fact;
- records a diagnosis-like or sensitive psychological inference without an
  explicit user statement and review path.

The semantic classification is therefore not claimed to be deterministic. The
enforcement decision over typed labels, evidence shape, TTL, and risk is
deterministic and testable; it is not left solely inside an extraction prompt.

### 9.3 Default policy

| Candidate | Default action |
|---|---|
| Explicit user request to remember | Auto-commit |
| Explicit correction or interaction boundary | Auto-commit/supersede when the target is unambiguous; otherwise pending review |
| Supported explicit fact in allowed schema | Auto-commit |
| High-confidence multi-turn inference | Pending review |
| Contradiction of an existing explicit memory | Pending review unless the user explicitly corrected it |
| Precise location derived only from IP | Discard; never promote automatically |
| Coarse source location with user confirmation | Pending or commit according to explicit wording |
| Temporary mood or active concern | Store only as TTL-scoped current state when useful; never auto-promote |
| Third-party, quoted, or fictional claim attributed to the user | Discard or correct subject; never store as user fact |
| Diagnosis-like inference | Discard |
| Background/auxiliary agent inference | Pending review; never auto-commit |

Policy is data-driven and testable. It must not be hidden only in an LLM prompt.

### 9.4 User controls

The runtime API must support:

- list pending candidates;
- approve or reject a candidate;
- inspect evidence before approval;
- retract a current memory;
- correct a memory, preserving superseded history;
- explain why a memory was stored or recalled;
- delete all memory and derived indexes for a persona.
- list and clear current relational state separately from durable memory.

CLI and GUI surfaces are separate delivery tasks. The storage/runtime API lands
first.

## 10. Context selection and budgeting

The current compact prompt takes a fixed number of recent rows. Replace implicit
ordering with an explicit selector.

The implemented `memory-context-v1` selector uses category priority, current-row
eligibility, explicit item caps, and a global estimated-token budget. It does
not yet rank by message relevance. Later selector versions may add these inputs:

- relevance to current content;
- source type;
- effective confidence after freshness decay;
- last reaffirmed and last used time;
- memory class and topic diversity;
- contradiction/current-status rules;
- item and token budget;
- whether the turn is expressive or investigative.
- correction/boundary priority and TTL validity;
- whether a value belongs to stable base profile or current relational state.

The expressive/investigative value comes from the single prepared
`ResponseAnalysis` described in section 7.3; the context builder never runs a
second classifier.

Budget selection must be deterministic across providers. The estimator applies
to the exact model-visible rendered text when that projection exists, using:

```text
estimated_tokens = ceil(ascii_codepoints / 4 + non_ascii_codepoints)
```

Structural labels and delimiters count as rendered text. During the Phase 1
compatibility path, `_rendered_tokens` serializes the complete selected item as
a conservative upper-bound projection even though current prompts render only a
subset such as `value_text`, summary, and note. Consequently
`estimated_tokens` is a selection-budget estimate, not provider-reported prompt
usage. Each category also has an explicit item cap, so a bad estimate cannot
make one category unbounded.
Provider-reported token usage may be recorded as telemetry and used to tune the
fixed coefficients in a later version, but it must not change selection within a
versioned snapshot policy.

Suggested default ordering:

1. current explicit profile slots relevant to the turn;
2. current explicit semantic memories;
3. reviewed inferred memories;
4. bounded recalled episodes when retrieval was triggered;
5. pending internalization events;
6. skill statistics only where routing or narration consumes them.

Every selected item adds a `RecallTraceItem`:

```python
RecallTraceItem(
    kind="semantic_memory",
    canonical_id="mem_...",
    reason="entity_match+fresh_explicit",
    score=0.91,
    source_message_ids=(41, 56),
)
```

This trace belongs in `turn_trace`; it is not model-visible unless a prompt
specifically needs an explanation.

### 10.1 Stable prefix and dynamic context

Prompt assembly should separate:

```text
stable system/skill instructions
  -> low-frequency BaseProfile digest
  -> per-turn CurrentContext and recalled episodes
  -> recent history and current message
```

This ordering can improve provider prefix-cache reuse without making cache
behavior a correctness dependency. The whole `MemoryContextSnapshot` remains a
per-turn object: recent history, pending events, time, and current state must be
allowed to change between turns. A future conversation-scoped BaseProfile
version may be pinned only after stable `conversation_id` semantics exist.

Prefix-cache hit rate, cached input tokens, latency, and cost must be measured
from provider telemetry before introducing extra freezing or digest machinery.
No unverified cost claim is an architecture requirement.

## 11. Security, privacy, and trust boundaries

Memory is persistent prompt input. Treat it as untrusted data even when it came
from an earlier assistant response or external source.

Requirements:

- Fence recalled memory as data, not instruction.
- Never concatenate raw source text into system-level instructions without a
  stable delimiter and explicit "historical/untrusted context" label.
- Scan candidate memory and recalled episode text for control-character and
  prompt-injection patterns before model injection.
- Keep the original canonical data available for user inspection even when its
  prompt-rendered form is blocked or redacted.
- Do not store credentials, API keys, private tokens, or exact IP addresses in
  semantic memory.
- Apply `SourceContextPolicy` before `AgentRuntime._persist_turn()` copies source
  metadata into `chat_messages.env_context`. Exact IP addresses and precise
  coordinates are removed before persistence, not stored and cleaned up later.
- An adapter may transiently derive a coarse region from IP for the current
  `SituationContext`, then discard the IP. Coarse location is persisted in
  `env_context` only with explicit user consent or an adapter policy that is
  visible and configurable. It is never evidence that the user lives there.
- Ensure source metadata does not silently overwrite an explicitly stated
  location memory.
- Preserve persona isolation in every query and index operation.
- Treat pasted stories, quoted messages, webpages, and third-party claims as a
  different subject until explicit evidence attributes them to the user.

Security scanning is defense in depth, not a substitute for typed prompt
boundaries or user deletion controls.

## 12. Failure isolation and background work

The durable user and assistant messages are committed before best-effort memory
maintenance. Memory failure must never roll back or hide a completed response.

### 12.1 Phase 1 behavior

- Keep the current synchronous call site while introducing the `MemoryRuntime`
  and typed outcome boundary.
- Record extraction duration, result, candidate counts, and stable error code.
- Add a configurable time budget; timeout leaves the checkpoint eligible for a
  future retry.

### 12.2 Phase 4 behavior

Move extraction/provider synchronization off the response-critical path only
after the work item itself is durable. A bare daemon thread is insufficient.
Use a SQLite-backed job/checkpoint state so process exit cannot silently lose a
required extraction window.

Writes for one persona are ordered. Slow external providers have bounded
timeouts and cannot block built-in memory or the next user-visible response.

## 13. LangGraph isolation design

### 13.1 Package boundary

Target layout:

```text
src/inland_empire/
  cognitive/
    contracts.py           # CognitivePipeline, state, patches, run result
    merge.py               # shared patch/accumulator semantics
    nodes/                 # framework-neutral domain nodes
    pipelines/
      langgraph.py         # graph construction and reducer adapter
      plain.py             # explicit Python control flow
  runtime/
    agent_runtime.py       # hydration/save orchestration
  memory_runtime/
    contracts.py
    context_builder.py
    policy.py
    episodic_search.py
    maintenance.py
```

This is a target direction, not a requirement to move every file in one patch.
Tracer-bullet changes should introduce boundaries before relocating modules.
Phase 0–1 landed the shared merge semantics as `cognitive/accumulator.py` and
the memory preparation/policy seam as
`memory_runtime/{contracts,runtime,source_policy}.py`. The target `merge.py`
maps to the existing accumulator rather than requiring a rename.
`episodic_search.py` and a dedicated write-policy module arrive in Phases 2–3;
`maintenance.py` remains Phase 4 work.

### 13.2 LangGraph adapter responsibilities

Only the adapter may own:

- `StateGraph` and `CompiledStateGraph` imports;
- reducer channel annotations;
- graph node registration and conditional edges;
- conversion between `CognitiveState` / `StatePatch` and LangGraph dictionaries;
- protection against undeclared-key loss while the adapter remains in use.

Domain node modules, memory modules, persistence modules, and
`ObservationResult` must import no LangGraph symbols. The unused legacy
`UserSession.agent_graph` model is removed rather than preserved as a
framework-neutral fiction; a compiled graph belongs to the `LangGraphPipeline`
instance or adapter-owned session state.

### 13.3 Plain pipeline responsibilities

The plain implementation explicitly runs the same nodes and shared merge logic:

```text
safety
  -> crisis response OR
  -> thought activation
  -> research resonance
  -> reality gate
      -> expressive branch OR bounded investigative/replan branch
  -> compose
  -> synthesis
```

It must use the same `NodeContext`, state model, merge function, tool budget,
trace sink, and effect ordering as the LangGraph adapter. It must not fork node
business logic.

### 13.4 Engine selection

During parity work, an injected factory or explicit development setting selects
the engine. Default remains LangGraph. Production behavior must not change from
an ambient environment variable without validation and a visible readiness or
status field.

Removing LangGraph is a later ADR, not an implicit consequence of this spec.

## 14. Parity and removal gate

LangGraph may stop being the default only when all conditions pass:

1. Deterministic node stubs produce equivalent `ObservationResult` structures.
2. Effect kinds, payloads, idempotency keys, dependencies, and order match.
3. Safety short-circuiting is identical.
4. Expressive/investigative routing and bounded replanning are identical.
5. Thought activation and research resonance events match.
6. Carry-forward fields and accumulator semantics match.
7. Turn traces identify the same visited stages and major decisions.
8. Save and ephemeral integration tests pass unchanged.
9. Existing demo/eval fixtures pass under both engines.
10. The plain implementation materially reduces dependency surface or state
    complexity; parity alone is not sufficient reason to migrate.

If these conditions are not met, LangGraph remains the implementation.

## 15. Delivery plan

### Phase 0 — Baseline and contracts

- Freeze golden deterministic results for expressive, crisis, factual,
  investigative, replan, activation, and internalization turns.
- Add framework-neutral `CognitivePipeline` and memory snapshot contracts.
- Wrap the existing LangGraph graph behind the pipeline interface without
  changing behavior.
- Move the compiled-graph reference out of `AgentSession`'s public surface and
  remove the unused LangGraph-typed `UserSession` model; only
  `LangGraphPipeline` owns the compiled graph.
- Add an import-boundary test preventing LangGraph imports outside its adapter
  and transitional compatibility modules.

Acceptance:

- Existing tests pass.
- `AgentSession.observe()` no longer exposes `CompiledStateGraph` in its public
  contract.
- `core/psyche_model.py` imports no LangGraph type and the unused `UserSession`
  graph holder no longer exists.
- No memory behavior changes yet.

### Phase 1 — Explainable memory context

- Introduce `MemoryContextSnapshot` and `RecallTrace`.
- Compute `ResponseAnalysis` once in `AgentRuntime` and pass it to both memory
  preparation and `AgentSession` (with legacy fallback inside the session).
- Move history, semantic memory, pending-event, source, and time hydration behind
  `MemoryRuntime.prepare_turn()`.
- Add deterministic item/token budgeting using the versioned estimator in
  section 10.
- Sanitize transient source/IP metadata before the durable `env_context` copy.
- Keep compatibility dictionaries for existing prompts and nodes.

Acceptance:

- Every selected memory has a canonical id and selection reason.
- Ephemeral and saved turns hydrate identical read context.
- No durable writes occur during `prepare_turn()`.
- Exact IP addresses and precise coordinates do not appear in newly persisted
  `env_context` rows.

### Phase 2 — Episodic search tracer bullet

- Add an external-content FTS5 table with canonical-row triggers.
- Implement trigram search, bounded short-CJK fallback, and anchored
  message-window hydration.
- Implement the dual recall channels: pre-turn snapshot retrieval and a bounded
  mid-turn `conversation_recall` tool result.
- Add explicit rebuild/readiness support.
- Add tests for CJK text, role filtering, persona isolation, deletion, and stale
  index recovery.

Acceptance:

- A saved phrase from outside `HISTORY_LIMIT` can be recovered with its original
  message id and surrounding context.
- Two-character Chinese terms and longer mixed-language phrases meet the agreed
  recall fixture threshold without a native tokenizer extension.
- Search results hydrate canonical rows before prompt use.
- Mid-turn recall changes the tool-result/trace stream but never mutates the
  pre-turn snapshot.
- FTS corruption/mismatch degrades recall but not normal observe turns.

### Phase 3 — Write policy and review

- Add candidate/audit storage and typed policy decisions.
- Route inferred, sensitive, and background-origin candidates to pending review.
- Add approve, reject, retract, and correct repository APIs.
- Add prompt-input fencing and memory injection scanning.
- Add explicit correction/boundary candidates with highest policy priority.
- Add typed durability, subject attribution, and generalization-risk checks.
- Add TTL-scoped current relational state, separate from durable profile facts.
- Add user-facing runtime APIs to inspect, correct, forget, and explain memory;
  CLI/GUI presentation may follow separately.

Acceptance:

- Rejected candidates never affect context.
- Approved candidates retain evidence and decision provenance.
- Explicit corrections preserve superseded history.
- A single emotional or situational turn cannot become a durable personality
  fact through the automatic path.
- Expired current state is excluded from snapshots and is never promoted merely
  because time elapsed.
- Quoted or third-party content is not attributed to the user.
- IP-derived location never becomes durable semantic memory without explicit
  user confirmation.

### Phase 4 — Failure-isolated maintenance

- Add durable memory maintenance jobs or equivalent checkpoint-backed work.
- Move extraction/provider synchronization off the critical response path.
- Add bounded retry, timeout, ordered per-persona writes, and shutdown reporting.
- Expose memory health and pending counts through status/health surfaces.

Acceptance:

- A slow/failing memory provider cannot delay the visible turn response beyond
  the configured budget.
- Process restart does not silently lose an eligible extraction window.
- Main turn persistence succeeds independently of maintenance outcome.

### Phase 5 — Plain pipeline parity spike

- Implement explicit Python control flow over the shared nodes and merge logic.
- Run the complete parity matrix under both engines.
- Compare complexity, trace quality, latency, dependency footprint, and failure
  modes.
- Write an ADR choosing one of: retain LangGraph, switch default, or continue
  dual support temporarily.

Acceptance:

- The comparison is evidence-based and reproducible.
- No engine switch occurs solely because a second implementation exists.

Result: completed. Six deterministic route fixtures and the offline reference
demo pass under both engines. ADR-0020 retains LangGraph as the default while
making the plain engine an explicit validated development option; removal or a
default switch still requires broader real-provider evidence and a later ADR.

## 16. Testing strategy

### Memory tests

- FTS result hydration, ranking bounds, windows, trigger synchronization, and
  explicit rebuild behavior;
- CJK fixtures covering two-character fallback, three-plus-character trigram
  matches, punctuation, and mixed Chinese/English text;
- profile isolation and deletion cascade;
- index rebuild idempotency;
- explicit versus inferred policy matrix;
- evidence validation and duplicate prevention;
- reaffirmation, supersession, correction, retraction, and freshness decay;
- correction priority and superseded-history preservation;
- transient-state TTL expiry and non-promotion;
- anti-generalization fixtures for one-time mood, silence, resolved problems,
  quoted text, third-party claims, and current versus home location;
- user inspection, correction, retraction, and deletion;
- source/location retention policy;
- exact-IP and precise-coordinate removal before `env_context` persistence;
- prompt-injection and control-character blocking;
- timeout, retry, restart, and ordered job behavior;
- recall trace completeness and token budget enforcement.

### Pipeline tests

- shared node contract tests independent of engine;
- engine parity tests over deterministic providers;
- crisis short-circuit;
- expressive and investigative routes;
- replan exhaustion and fallback;
- accumulator ordering for monologues, tool results, and effects;
- no undeclared state loss;
- immutable pre-turn snapshot plus separately traced dynamic recall results;
- `ObservationResult` compatibility;
- save/ephemeral behavior through real `AgentRuntime` integration.

### Boundary tests

- memory and persistence modules import without LangGraph installed;
- only the LangGraph adapter imports `langgraph`;
- `core/psyche_model.py` stores no compiled graph or LangGraph-typed field;
- no cognitive pipeline performs durable writes;
- no index result bypasses runtime-truth hydration;
- no snapshot writer overwrites thought progression fields.

## 17. Observability

Add stable fields to `turn_trace` and health/status output:

- memory snapshot item counts and estimated tokens by category;
- pre-turn and mid-turn episodic search triggered/not-triggered and reason;
- canonical ids recalled, without duplicating private content in logs;
- extraction mode, duration, and outcome code;
- candidate counts by policy decision;
- current-state items created, expired, cleared, or explicitly promoted;
- correction count and prevented-generalization reason codes;
- pending review count;
- FTS index status/fingerprint, tokenizer, and short-CJK fallback usage;
- cognitive engine name and version;
- visited pipeline stages and replan count;
- provider timeout/degradation indicators.

Phase 1 currently emits the pre-turn trace at the compatibility key
`turn_trace["memory_recall"]`. Before Phase 2 adds dynamic recall, migrate this
additively to the canonical namespace `turn_trace.memory.pre_turn`; Phase 2
emits tool-channel events at `turn_trace.memory.dynamic_recalls`. Readers must
accept the Phase 1 alias during migration, and new writers stop emitting the
alias only after adapters and fixtures have moved.

Recall attribution should extend beyond "which memory was selected". Routing,
skill execution, and synthesis may append the canonical memory ids they actually
consumed or cited to `turn_trace.memory.influences`, grouped by stage and skill.
This is trace-only provenance and must not turn cognitive nodes into memory
repository clients.

Logs must avoid raw sensitive memory content by default.

## 18. Compatibility and migration

- Existing SQLite rows remain valid; migrations are additive.
- Existing `user_memories`, evidence, and checkpoints stay canonical.
- Existing Chroma collections and thought boundaries do not change.
- `AgentRuntime.observe()` signature remains stable.
- `AgentSession.observe()` keeps accepting current context arguments while the
  typed snapshot is introduced.
- `ObservationResult` fields remain backward-compatible; new recall metadata is
  additive.
- LangGraph remains an installed dependency until a later accepted ADR removes
  it.
- Runtime data and indexes are never deleted or reset automatically.

## 19. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Memory scope grows into a generic platform | Keep categories and ownership tied to `observe()` and personal context |
| FTS results are mistaken for current truth | Source-first labeling and canonical hydration |
| Inferred memories feel invasive | Pending review, evidence display, correction and deletion |
| One bad evening becomes a permanent user trait | Separate TTL current state; typed anti-generalization policy |
| Quoted content becomes a false user fact | Explicit subject attribution and evidence tests |
| Cache optimization makes context stale | Freeze only stable prefixes; measure cache telemetry; keep per-turn snapshot correctness |
| IP/location metadata becomes surveillance | Strip exact IP/coordinates before persistence; coarse context requires visible policy/consent |
| Async maintenance loses writes | Durable job/checkpoint before background execution |
| Dual engines double maintenance | Time-box parity spike; shared nodes/merge logic; ADR decides outcome |
| Plain pipeline subtly changes behavior | Golden fixtures and structural/effect parity gates |
| LangGraph adapter keeps leaking | Import-boundary tests and framework-neutral contracts |
| Security scanner hides legitimate memory | Preserve canonical text for inspection; block only prompt rendering |

## 20. Decisions made by this spec

1. Memory management is a first-class runtime capability, not a LangGraph node
   concern.
2. Episodic conversation recall and semantic memory are separate systems.
3. SQLite remains runtime truth; FTS5 and Chroma remain derived indexes.
4. Pre-turn context is an immutable, explainable snapshot; recall discovered
   mid-turn is a separate bounded tool result and trace event.
5. Inferred and sensitive writes require an explicit policy and are reviewable.
6. Precise IP-derived location is not durable memory by default.
7. Memory maintenance is best-effort relative to the main turn but must have
   durable retry state before becoming asynchronous.
8. LangGraph is isolated behind a `CognitivePipeline` contract and remains the
   default until parity and simplification are demonstrated.
9. Any eventual LangGraph removal requires a separate ADR.
10. `ResponseAnalysis` is computed once in `AgentRuntime` for managed calls and
    shared by memory selection and cognitive execution.
11. Stable profile, current relational state, and episodic history are separate
    context layers with independent retention and budgets.
12. Explicit user corrections and interaction boundaries have the highest
    memory-write priority.
13. One-time emotion, silence, quoted content, and model inference cannot become
    durable user facts through automatic generalization.
14. Prefix caching is an optimization of stable prompt segments, not a reason to
    freeze the complete per-turn memory snapshot.
15. Skills remain a core domain capability; memory provenance may explain how
    recall affected routing and skill output, but memory does not replace skills.

## 21. Follow-up ADRs

Implementation should produce focused ADRs when the relevant phase begins:

- FTS5 conversation index and explicit rebuild policy;
- semantic memory candidate approval defaults;
- transient relational state retention and promotion policy;
- explicit correction priority and anti-generalization policy;
- user memory inspection, correction, and deletion contract;
- stable BaseProfile digest and prefix-cache policy, if telemetry justifies it;
- memory context snapshot contract and budgeting policy;
- situational source metadata sanitization and retention policy;
- durable background memory maintenance mechanism;
- cognitive pipeline engine selection after the parity spike.

## 22. Reference inspiration

Hermes Agent revision `8911e2e0edf750b104edbdc106d63d6cdac88524` was used as
a design reference for:

- bounded curated memory versus searchable complete session history;
- FTS5 discovery and anchored context-window recovery;
- memory-provider lifecycle and failure isolation;
- memory write approval with durable pending records
  (`tools/write_approval.py`, integrated by `tools/memory_tool.py`, surfaced as
  `/memory pending`);
- memory recall indicators and prompt-input fencing.

This spec adopts those operational patterns selectively. It does not copy
Hermes' agent loop or make Hermes' flat memory files authoritative, because
Inland Empire's evidence, freshness, thought lifecycle, save gating, and
runtime-truth boundaries are stronger domain requirements. The semantic-memory
candidate lifecycle, evidence model, and policy matrix in section 9 are Inland
Empire designs extending the narrower Hermes approval mechanism.

DeepSeek Harness was a secondary design reference for capability seams,
checkpoint-backed durability, and approval protocols, especially
`packages/interaction/user-approval`,
`packages/session/session-checkpoint-policy`, and the provider-style package
boundaries under `packages/llm`. These references inform contracts and
invariants; they are not runtime dependencies.
