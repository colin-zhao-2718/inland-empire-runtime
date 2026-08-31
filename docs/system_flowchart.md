# System Flowchart

Complete runtime flow for the narrative journal engine (as of 2026-08-15),
following [product_direction.md](product_direction.md).

- **Solid edges** — in-turn control flow.
- **Dashed edges** — data flow (context reads, emitted effects, cross-turn
  events).

All nodes are implemented (as of 2026-08-15): the `AgentRuntime` seam,
`research_resonance`, the atomic `advance_thought_research` effect, the
`INTERNALIZATION_SURFACE_LIMIT`-bounded surfacing loop, and the demo persona
entry (`ie demo`). Line style expresses data flow, nothing else.

```mermaid
flowchart TD
    %% ============ ADAPTERS ============
    subgraph AD["Adapters — thin layers"]
        CLI["CLI<br/>ie gui / ie observe / ie save / ie demo / ie status / ie init"]
        HTTP["HTTP<br/>ie serve (browser extension)"]
    end

    %% ============ RUNTIME ORCHESTRATION ============
    subgraph RT["AgentRuntime.observe(persona_id, content, save_policy)"]
        GS["AgentManager.get_session()<br/>bootstrap · narrative repair · trigger index sync"]
        HY["hydrate per-turn context<br/>chat history · memory · pending events"]
    end

    %% ============ ENGINE ============
    subgraph EN["AgentSession.observe() — effect-producing engine boundary<br/>reads runtime state · no direct durable persistence writes"]
        RM["analyze_response_mode<br/>deterministic heuristic default · LLM optional"]
        G["CognitivePipeline<br/>LangGraph default / Plain development engine"]
        SAFE["safety_check<br/>rule floor · crisis detection"]
        CRISIS["crisis_response"]
        THACT["thought_activation<br/>runtime truth: internalized-only candidates<br/>vector ranking → hydrate · skips strict factual"]
        RG["reality_gate<br/>factuality × time-sensitivity"]
        RESO["research_resonance<br/>researching thoughts · deterministic trigger match<br/>drives progress via effect"]
        BF["background_fetch<br/>web grounding (optional)"]
        RES["intent_resonance"]
        ROUTE["skill routing<br/>anchor + chorus"]
        EXEC["execute_skills<br/>parallel voices + dice rolls"]
        CAB["thought_cabinet<br/>turn bookkeeping · no in-memory mutation"]
        COMP["compose_plan"]
        SYNTH["synthesis"]
        PLAN["plan_investigation<br/>Hybrid ReWOO"]
        VAL["validate_plan"]
        EXECPLAN["execute_plan<br/>tool registry · budget"]
        EVAL["evaluate_evidence"]
        SOLVE["solve_with_evidence"]
        FB["investigation_fallback"]
    end

    OR["ObservationResult<br/>monologues · response · psyche snapshot<br/>effects · turn_trace"]
    APP["EffectApplier — save-gated<br/>record_thought_activation<br/>advance_thought_research (atomic: progress<br/>+ internalization + pending event)<br/>messages · memories · metadata"]
    subgraph DB["Storage — SQLite + Chroma (local-first)"]
        TBL["user_thoughts · thought_definitions · user_thought_triggers<br/>memories · checkpoints · runtime_metadata"]
        SQL["SQLite + Chroma"]
    end
    LOOP["Long-horizon loop<br/>internalization event → voices react next turn<br/>memory consolidation · return hook"]

    CLI --> GS
    HTTP --> GS
    GS --> HY
    HY --> RM
    RM --> G
    G --> SAFE
    SAFE -->|crisis| CRISIS
    CRISIS --> OR
    SAFE -->|ok| THACT
    THACT --> RG
    RG -->|expressive| RESO
    RESO --> BF
    BF --> RES
    RES --> ROUTE
    ROUTE --> EXEC
    EXEC --> CAB
    CAB --> COMP
    COMP --> SYNTH
    SYNTH --> OR
    RG -->|investigative| PLAN
    PLAN --> VAL
    VAL -->|valid| EXECPLAN
    VAL -->|failed| FB
    EXECPLAN --> EVAL
    EVAL -->|solve| SOLVE
    EVAL -->|replan| PLAN
    EVAL -->|fallback| FB
    SOLVE --> COMP
    FB --> COMP
    OR --> APP
    APP -->|save_policy · atomic| TBL
    TBL --> SQL
    SQL -.->|context reads| HY
    DB -.->|eligible thought ids| THACT
    RESO -.->|advance_thought_research effect| OR
    TBL -.->|pending internalization events| LOOP
    LOOP -.->|next turn: pending events → hydrate| HY

```

## Reading guide

- **Adapters** call `AgentRuntime.observe()`, not the graph
  directly — so "remembers by default" without each adapter hand-building
  context.
- **`AgentSession.observe()`** is the *effect-producing engine boundary*: it
  may read runtime state and perform web/tool I/O, but it never executes
  durable persistence writes itself — it only emits `EffectIntent`s.
- **`CognitivePipeline`** is the framework-neutral execution seam. The current
  default `LangGraphPipeline` privately owns the compiled graph, while the plain
  parity engine uses explicit Python control flow; changing the
  default engine requires parity evidence and a separate ADR.
- **Two gates in the thought system** (per the direction document):
  - `research_resonance` — researching thoughts, deterministic trigger match,
    drives progress. Lives inside the **expressive** branch; strict
    factual/investigative turns skip it. Progress is persisted only through
    the atomic `advance_thought_research` effect.
  - `thought_activation` — internalized-only candidates (runtime truth),
    routes voices and provides resolution modifiers; also skips strict
    factual turns.
- **Single writer**: thought `progress`/`state` are persisted only by the
  atomic effect; the psyche snapshot never writes those fields again (the CLI
  must stop batch-overwriting thoughts after applying effects).
- **Atomic transition**: `advance_thought_research` does progress update +
  internalization + pending event creation in one transaction; there is no
  separate internalization effect. A pending event is surfaced on the next
  `observe()` and acknowledged only if that turn persists; ephemeral turns may
  display but never consume it.
- **Cache consistency**: after a save-gated application the cached session is
  invalidated (v1), so the next access re-hydrates from storage.
- **Long-horizon loop**: pending internalization events are created by the
  atomic effect via the applier into storage, then surfaced on the next turn's
  hydration so the voices react — the return hook. The thought cabinet only
  *surfaces* events; it never creates or persists them.
- For README embedding later, split this into two diagrams: *single-turn
  runtime* (adapters → engine → result) and *long-term state / effects*
  (result → applier → storage → next-turn hydration).
