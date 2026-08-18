# Product Direction

> Status: working direction document — records strategic decisions, not a
> commitment to ship every item. Read alongside
> [runtime_architecture.md](runtime_architecture.md) (current code) and
> [AGENTS.md](../AGENTS.md) (rules for coding agents).

This document records *why the engine exists and where it is heading*. It was
written after a strategy review in August 2026 and revised after two
independent reviews of that direction; the decision log at the bottom captures
the individual calls so future reviews do not re-litigate them.

**One-liner (2026-08-14):**

> Inland Empire is an open-source narrative journal engine: your experiences
> awaken different inner voices, and thoughts grow and internalize over days
> and weeks.

This explains why a user cares — better than "stateful agent runtime" — and is
safer and more original than "psychological analysis tool".

---

## 1. What this project is (and is not)

**Is:** a narrative cognition engine. Content goes in, a polyphonic chorus of
character voices responds, a thought cabinet evolves, memories accumulate. The
stable API is `AgentSession.observe()`; adapters (CLI, HTTP, future MCP) are
thin layers over it.

**Is not:**

- **A chat website.** "Another chat site" is a red ocean. Note: *not having a
  chat website does not mean having no interface* — the engine needs an
  authoritative reference experience (§3) for anyone to feel the long-horizon
  state at all.
- **A psychological analysis tool.** The engine *performs* inner voices; it
  does not diagnose or analyze the user. See §2 — this is a deliberate
  positioning and compliance boundary.
- **A work-scenario tool.** Wiring this into coding agents (Claude Code,
  Codex, MCP-as-tool) was explored and rejected: work contexts need utility,
  not persona.

## 2. Positioning: performance over analysis

The engine's differentiator is a curated voice layer (24 skill voices,
Disco-Elysium-style dialogue corpus, game-seeded thought definitions). The
value is *experiencing* your inner voices, not being *told* about yourself.

- **Decision (2026-08-14):** the primary output mode is **performance**.
  Voices react, judge, whisper, fail dice rolls. Psychological depth is
  experienced, not diagnosed.
- **Why:** (a) the engine today already delivers this — no new core
  capability needed; (b) "deep analysis of the user's psychology" is a
  regulated claim in many jurisdictions and turns any crisis misjudgment into
  an incident; (c) performance positioning is more original and safer.
- **Analysis as an optional later feature only:** a *periodic voice review*
  (weekly/monthly, "what your voices noticed this week") stays in voice
  register — narrative summary, never a psychological report.

## 3. Audience and form: open source with an experience layer

Not productization (no growth/commercial onboarding tooling — see §9). The bar
for open source is different:

> **A stranger goes from `clone` to "wow" in 5 minutes, without asking
> questions.**

This requires an *experience layer* on top of a personal tool. ✅ Implemented
(2026-08-15):

- **One-command demo that runs offline** — `ie demo` seeds the persona and
  runs a scripted three-day tour with **no real LLM calls** (deterministic
  stubs, following the provider-free pattern of `scripts/run_demo.py` and
  `data/evals/`).
- A **seeded demo persona that has "lived for a year"**: pre-owned thoughts in
  different states (one discovered, one ~80% researched, one just
  internalized), a memory history, real skill usage stats — so a first-time
  user sees evolution on day one. The persona is ownership-guarded: `ie demo`
  never adopts or resets an unrelated user named "demo".
- The demo persona's real `skill_stats` forced fixing the no-op snapshot —
  done as part of §7.4.

**Main line (decision 2026-08-14):** the engine-vs-experience tension is
resolved explicitly as:

> An embeddable narrative cognition engine, **with an authoritative personal
> journal reference experience**.

The reference experience is how strangers feel the long-horizon state in five
minutes. ✅ Implemented (2026-08-15): `ie gui` serves a local interactive
browser interface (stdlib server + single static page over `AgentRuntime`) —
journal input, polyphonic voice cards with dice rolls, synthesis, a live
thought-cabinet sidebar, cross-day internalization notices, a save toggle
(default on), and a one-click demo persona. The CLI stays for power users;
the GUI is the demo surface.

**Validation: 7-day qualitative pilot (decision 2026-08-14).** Before
taste-based initialization (§6) and before wider promotion, run **5–10 real
users through 7 days of continuous use**. This is a *qualitative pilot* for
finding problems — it is not evidence of retention. Success criteria are
written in advance:

- how many participants complete at least 5 days of input;
- whether they voluntarily return to check thought changes;
- whether internalization feels *related to their own experiences*, not a
  background counter;
- whether voices start repeating, annoying, or distressing;
- whether users can distinguish performance from psychological diagnosis.

The pilot still needs basic informed consent, privacy handling, and a data
deletion path — these are not "onboarding compliance", they are the minimum
for testing with real people.

## 4. Core loop

**Day loop (one turn):**

```text
user writes today's observation / feeling / event
  -> observe() expressive path
  -> research resonance: does today's input resonate with a researching thought?
       (expressive turns only; strict factual / investigative turns skip)
       deterministic trigger match over researching thoughts
       ONLY the resonated thought gains +1 progress; others stall
  -> runtime activation: does today's input activate an internalized thought?
       (existing vector trigger match; internalized-only candidates)
       activated thoughts join voice/behavior routing and provide resolution modifiers
  -> 3-5 voices respond (anchor + chorus)
  -> synthesis: polyphonic reply — reacts, never analyzes
  -> effects applied (save-gated): message, activation counts, memory candidates,
       atomic advance_thought_research (progress + internalization + pending event)
```

Two distinct gates, by design (decision 2026-08-14):

| Mechanism | Applies to | Effect | Event |
|---|---|---|---|
| Research resonance | researching thoughts | advances research progress (fixed +1); no modifiers yet | `thought_research_resonance_event` |
| Runtime activation | internalized thoughts | routes voices/behavior; resolution modifiers | `thought_activation_event` |
| Internalization | researching → internalized | cross-day state transition, return hook; created atomically by `advance_thought_research` (§7.1b) | `thought_internalization_event` |

This preserves the established runtime truth — *only internalized thoughts are
activatable* — and adds the missing research loop on top.

**Week/month loop (the long-horizon mechanic):**

- **Resonance-gated growth.** A thought only advances when the user's actual
  input resonates with it (research resonance). Internalization is the payoff
  of *relevant experience*, not a turn counter. The current code violates
  this twice: `ThoughtCabinet.update_progress` advances every researching
  thought by +1 per turn unconditionally, and researching thoughts are not
  even in the activation candidate set today (eligibility filters on
  `state = 'internalized'` in SQLite and the trigger index sync).
  The resonance mechanism was added as the tracer bullet (§7.1).
- **Thought internalization as the return hook.** When a resonated thought
  reaches its progress cap, it internalizes — a *cross-day event* the user
  comes back to see, surfaced by the voices at the next turn ("the thought
  settled"). This is the retention mechanism: ordinary companion apps have no
  evolving state; the thought cabinet does. (Requires §7.1 first — see §7.2.)
- **Memory consolidation.** Fact memory extracts stable facts from writing;
  checkpoints compress old turns into long-term memory (partial today).
- **Periodic voice review** (later, optional): the voices summarize the week
  in narrative register — "Inland Empire noticed you mentioned the same city
  three times."

**Input mix (decision 2026-08-14):** active writing (journal/reflection) is
the primary loop; passive observation of a user's content stream is a later,
optional enhancement — never a requirement to use the product.

## 5. Two entry paths

| Path | Mechanism | Solves |
|---|---|---|
| Experience | Seeded demo persona (see §3) + one-command demo, provider-free | First turn shows long-horizon evolution |
| Personalization | Taste-based initialization (§6) | Blank-slate onboarding becomes a personal, diegetic opening |

Both paths share the same derivation core where applicable.

## 6. Taste-based initialization (spec)

**Input:** a list of music / movies / games / books (optionally with
annotations).

**Output:** base attribute allocation + a small set of initial owned thoughts.

**Init is the first turn, not a config step.** Feed the list through the
existing expressive path so the voices react to it ("Inland Empire noticed
that album…"), while mechanical derivation (attributes, thoughts) happens in
parallel from the same input. The performance layer and the mechanics layer
are co-generated.

**Derivation core (decision 2026-08-14): deterministic-first, LLM optional.**

- `logic/taste_profile.py` (or similar): works → tags → attributes/thoughts,
  deterministic mapping table.
- Seed corpus under `data/source_data/` (start with 50–100 well-known works;
  contributors can extend it). Unknown works fall back to defaults.
- Optional LLM classification of unknown works behind an env switch, the same
  pattern as `LLM_DYNAMIC_RESPONSE_MODE` — never a blocking default.
- **Reuse existing assets by inversion:** `game_thought_definitions.json`
  entries already carry `trigger_semantics` and `research_modifiers`; match
  derived themes against trigger semantics to suggest thoughts "a person with
  this taste would own." No new content needed.
- **Explainability is the wow:** every attribute point and every suggested
  thought must trace back to specific works. Users see the engine's
  interpretation of their taste, not an opaque stat block.
- **Sparse start:** 1–2 initial thoughts, so the growth arc (consistent with
  §4's long-horizon vision) stays visible.
- CLI surface: `ie init --taste "…"` (and/or interactive).

**Gating:** implementation is deferred until the 7-day pilot (§3) passes.
Onboarding polish is not the biggest current uncertainty; whether the thought
cabinet *feels* earned is. Do not expand the works→tags corpus before then.

## 7. Engine work stack

Priority order (revised 2026-08-14 after external reviews).

> **Implementation status: items 1–7 and 9 are implemented and merged as of
> 2026-08-15** (research resonance + atomic progression, cross-day
> internalization surfacing, `AgentRuntime` orchestration with CLI/serve on
> the seam, real `skill_stats`, single validated state schema, seeded demo
> persona + `ie demo`, clean-room voice pack + export, voice style guardrail).
> Item 8 (taste-based initialization) remains gated on the 7-day pilot (§3).

1. **The thought-progress mechanic** — single owner, atomic transitions
   (revised 2026-08-14 after the pre-build design review):
   a. **Research resonance is separate from runtime activation.**
      Current runtime truth makes only internalized thoughts activatable
      (eligibility queries filter `state = 'internalized'` in SQLite; the
      trigger index only syncs internalized thoughts), so
      "input activates a researching thought" cannot happen as written. Add a
      relevance match over researching thoughts
      (`thought_research_resonance_event`) that drives progress; keep runtime
      activation (`thought_activation_event`) for internalized thoughts and
      their resolution modifiers. Do not broaden "activation" to include
      researching thoughts, and do not reuse `user_thought_triggers` — it must
      stay internalized-only.
   b. **Single writer.** The CLI's `_persist_observation` currently applies
      effects first, then batch-overwrites all thought fields from the psyche
      snapshot (`update_user_thoughts`); an effect-driven `progress +1` would
      be clobbered by the stale snapshot. Rule: thought `progress`/`state` are
      persisted **only** by the atomic effect; the psyche snapshot stops
      persisting those fields. **Ephemeral observations never advance durable
      or cached progression** (a non-save `ie observe` must not pollute the
      cached session).
   c. **Atomic transition.** One effect kind, `advance_thought_research`:
      atomically read/update progress → on threshold, switch to
      internalized → create the pending internalization event — all in one
      transaction. There is **no separate internalization effect** (a split
      could commit progress but lose the transition). A pending event is
      surfaced on the next `observe()` (hydrated into the turn) and
      acknowledged only if that turn is persisted; ephemeral turns may display
      but never consume it. (The current `EffectApplier`
      only supports `record_thought_activation` — the new effect kind is
      required.)
   d. **Cache consistency.** `AgentManager` caches `AgentSession`/`UserPsyche`;
      effect-driven writes leave the cache stale. v1: invalidate the cached
      session after a save-gated application (`clear_session`), re-hydrate on
      next access. Per-turn re-hydration is a later optimization.
   e. **Research resonance retrieval contract.** Mirror the activation
      boundary: runtime truth list researching thought IDs → rank within those
      candidates → hydrate → threshold hit = fixed +1. v1 uses deterministic
      trigger-semantics matching (no new vector index; offline-testable); a
      dedicated research vector index is a later option.
   This item is the prerequisite for cross-day events (§7.2) and the whole
   "earned growth" thesis.

   **First ticket (merged 2026-08-14): research resonance tracer bullet.**
   SQLite single persona, fixed +1, save-gated, ephemeral unchanged, pending
   event at threshold, with an integration test through
   `AgentRuntime → AgentSession → EffectApplier → reload session`.
2. **Cross-day internalization events.** ✅ Implemented (2026-08-15). The
   atomic `advance_thought_research` creates the pending internalization event
   when progress reaches the cap (§7.1c). The next `observe()` turn hydrates
   and surfaces the pending event so the voices react ("the thought settled");
   if that turn is persisted successfully, it acknowledges the event. This is
   the return hook from §4. Surfacing is bounded
   (`INTERNALIZATION_SURFACE_LIMIT = 3` events per turn) and **safety-gated**:
   a turn that short-circuits on safety does not acknowledge the surfaced
   events — they stay pending for the next normal turn.
3. **Automatic context hydration via an orchestration layer.** Implemented
   (2026-08-14): `AgentRuntime.observe(persona_id, content, save_policy)` is
   the adapter entry. It resolves the session, hydrates per-turn context on
   EVERY turn (chat history, memory context, last-turn intents, pending
   internalization events), runs `AgentSession.observe()`, and under a save
   policy persists the full turn, applies effects, acknowledges surfaced
   events, and invalidates the cached session:

   ```text
   AgentRuntime.observe(persona_id, content, save_policy)
     -> AgentManager.get_session() (ephemeral: transient session fallback)
     -> per-turn read: history / memory context / pending events
     -> AgentSession.observe(...prepared context)
     -> save: persist turn + apply effects + acknowledge + invalidate
   ```

   `AgentSession.observe()` stays the **effect-producing engine boundary**: it
   may read runtime state and perform web/tool I/O, but it never executes
   durable persistence writes directly. The CLI (`ie observe`, `ie serve`)
   calls `AgentRuntime` — the old adapter-side context/persistence
   orchestration (`_persist_observation`, manual hydration) is deleted.
4. **Real `skill_stats` snapshot.** ✅ Implemented (2026-08-15). Previously
   `agent.py`'s `_find_skill_stat` was a no-op; the snapshot's `skill_stats`
   always reported `activated_count: 0`. Now `UserPsyche.skill_stats` is
   populated from storage and the snapshot carries real counters, refreshed
   post-persist by `AgentRuntime`.
5. **Single validated graph state schema.** ✅ Implemented (2026-08-15).
   `CARRY_FORWARD_FIELDS` is the framework-neutral single source of truth in
   `cognitive/contracts.py`;
   `validate_carry_forward_schema_parity()` enforces that every carry field is
   declared in both `AgentState` (TypedDict) and `InitialAgentState` (pydantic),
   so misspelled/undeclared keys fail loudly instead of silently.
6. **Seeded demo persona + reference experience.** ✅ Implemented (2026-08-15).
   `ie demo` seeds an ownership-guarded demo persona (original thoughts in the
   three lifecycle states, memory history, real skill stats) and runs a
   scripted three-day tour (resonate → internalize → surface/ack) with zero
   real LLM calls.
7. **Clean-room voice pack.** ✅ Implemented (2026-08-15). See §8 — the default
   experience ships with an original 24-skill voice pack (packaged with the
   wheel); `scripts/export_original_corpus.py` moves the third-party corpus out
   of the distributable tree (fail-closed).
8. **Taste-based initialization.** §6 implementation — gated on the 7-day
   pilot (§3).
9. **Voice style guardrail** (flagged by the first real-model review): the
   polyphony is distinctive but drifted aggressive/humiliating
   ("卑微期待", "盲从者") on a neutral journal entry. ✅ Implemented
   (2026-08-15): "尖锐但绝不羞辱" is enforced in the synthesis and skill
   prompts with explicit banned words, and `style_guardrail_01` is in the
   deterministic eval set.

## 8. Copyright risk

The project's strongest differentiator is the voice layer — 24 skill voices,
the Disco Elysium-style dialogue corpus, game-seeded thought definitions. The
same asset is the hardest to control: `data/source_data/skill_dialogues.json`
(~13 MB) is game dialogue © ZA/UM, tracked and distributed with the repo. The
README copyright notice and takedown promise do not, on their own, resolve
public distribution risk.

Actions:

- Run a **clean-room test**: with the original corpus removed, does the
  experience still hold? The clean-room scope covers more than
  `skill_dialogues.json` — audit all of:
  - the 24 skill names and their character designs;
  - thought names, `problem`, and `resolution` texts;
  - original dialogue and lore (the dialogue corpus);
  - the project name and visual identity;
  - demo persona content (does it embed original material?).
  Otherwise it is easy to ship an "original dialogue pack" yet still be unable
  to distribute the whole experience independently.
- Build an original or clearly-licensable voice pack; make the original corpus
  user-imported / optional / removed.
- Before any wider public promotion, get professional confirmation of the
  copyright boundary.

This is a distribution prerequisite, not a feature: the project's independent
life depends on the clean-room experience being good on its own.

## 9. Anti-goals (explicitly not doing)

- No chat website / hosted chat product.
- No psychological analysis or diagnosis claims, in any copy.
- No work-scenario integrations (coding-agent MCP/tooling).
- No **growth/commercial** onboarding tooling (retention funnels, monetization,
  onboarding compliance) — only an experience layer. Real-user pilots still
  get basic informed consent, privacy handling, and data deletion (§3).
- No auto-rebuild of runtime data (per AGENTS.md; bootstrap stays explicit).
- No new maintenance burden on dead paths: legacy thought-trigger dual-read
  debug code, unused `MemoryGraph`, and stale web-layer references should be
  removed rather than preserved (see also runtime_architecture.md).

## 10. Decision log

Architectural decisions that carry rationale or consequences worth preserving
also have individual records under `docs/adr/`; operational incident stories
live under `docs/postmortem/`. The table below remains the canonical
chronological log.

| Date | Decision |
|---|---|
| 2026-08-14 | Output is **performance-first**: voices perform, never analyze. Analysis only later, as optional voice-register periodic review. |
| 2026-08-14 | Long-horizon loop is **active-writing-first** (journal/reflection), passive content-stream observation later and optional. |
| 2026-08-14 | Form is **open source + experience layer**, not productization. Bar: clone → wow in 5 minutes. |
| 2026-08-14 | Taste-based initialization is a second entry path; derivation core is **deterministic-first with optional LLM** (env-gated, never blocking). |
| 2026-08-14 | **Thought progress is resonance-gated**: only the resonated researching thought advances; uniform per-turn advancement is a bug to fix, not a design. |
| 2026-08-14 | Main line is **engine + authoritative journal reference experience**; CLI-first reference experience, local interface later and optional. |
| 2026-08-14 | **Validation gate**: 5–10 real users, 7 days (qualitative pilot with pre-written success criteria), before taste-init implementation and wider promotion. |
| 2026-08-14 | **Copyright**: clean-room voice pack is a distribution prerequisite, run in parallel; audit extends beyond the dialogue corpus to names, thoughts, identity, and demo content. |
| 2026-08-14 | **Research resonance and runtime activation are separate mechanisms** with separate events (`thought_research_resonance_event`, `thought_activation_event`, `thought_internalization_event`); "internalized-only activatable" runtime truth is preserved. |
| 2026-08-14 | **Thought progress/state transitions are save-gated EffectIntents**; ephemeral observations never advance durable or cached progression. |
| 2026-08-14 | **Single writer**: thought `progress`/`state` are persisted only by the atomic `advance_thought_research` effect; the psyche snapshot stops persisting those fields (CLI's snapshot overwrite after effect application is the clobber to remove). |
| 2026-08-14 | **Atomic transition**: `advance_thought_research` does progress update + internalization + pending-event creation in one transaction; no separate internalization effect; pending events are acknowledged only after the next persisted turn. |
| 2026-08-14 | **Cache invalidation v1**: invalidate the cached session (`clear_session`) after a save-gated application; per-turn re-hydration is a later optimization. |
| 2026-08-14 | **Resonance retrieval contract v1**: runtime-truth list researching IDs → rank within candidates → hydrate → threshold = fixed +1; deterministic trigger-semantics matching in v1 (no new vector index); `user_thought_triggers` stays internalized-only. |
| 2026-08-14 | **v1 uses fixed progress** (+1 on relevance threshold hit, +0 otherwise); raw vector scores are never used for weighting until calibrated tiers exist behind real data. |
| 2026-08-14 | **Runtime orchestration seam**: `AgentRuntime.observe(persona_id, content, save_policy)` owns per-turn context hydration and save-gated effect application; `AgentSession.observe()` remains the effect-producing engine boundary (no direct durable writes). |
| 2026-08-14 | **Postgres backend removed**: the runtime is local-first (SQLite + Chroma). Postgres was added for a hosted web product that was dropped; a hosted/multi-user deployment would be a new decision, not a default. `DATABASE_BACKEND=postgres` is rejected; do not re-add a hosted backend as a default. |
| 2026-08-15 | **Local interactive GUI (`ie gui`) is the reference-experience surface**: stdlib server + one static page over `AgentRuntime`; saves by default with an opt-out toggle; one-click demo persona; zero web framework / frontend build. A local single-user interface does not violate the "no chat website" anti-goal (§9) — no hosted service, no accounts. |
| 2026-08-16 | **LLM client capability split** (ADR-0006): `llm/client.py` god-module split into transport / structured / anthropic adapter / search+grounding / image generation; big-bang, no shims. |
| 2026-08-16 | **Runtime store explicit boundary** (ADR-0007): `runtime_store` explicitly re-exports the SQLite barrel; facade and dynamic `__getattr__` removed; guardrail test pins the re-export parity. |
| 2026-08-16 | **Config single home** (ADR-0008): all env reads/coercion in `config.py` per-call getters + `ENV_CATALOG`; provider JSON secrets prefer `api_key_env` references. |
| 2026-08-16 | **Stable error codes & outcomes** (ADR-0009): `errors.py` taxonomy; best-effort pipelines report typed outcomes, never raise to turn persistence. |
| 2026-08-16 | **Skill selection single owner** (ADR-0010): background→preferred-skill mapping lives in `skills_router.py`; cognition and response-mode consume it. |
| 2026-08-16 | **Adapter dedup + observability layering**: HTTP adapters are thin shells over `adapters/http_common.py`; loggers use module-path names (`__name__`); `turn_trace` is a pure renderer — environment facts are captured by the engine. |
| 2026-08-16 | **Branded ids** (ADR-0011): `UserId`/`ThoughtId` NewType brands at the effect-application seam; rollout is incremental (extend mypy `files` as modules get branded). |
| 2026-08-16 | **Model-visible ⟺ logged** (ADR-0012): a transport-seam test pins that every provider HTTP body's messages equal the `chat_request` trace record — observability is falsifiable, not aspirational. |
| 2026-08-18 | **Framework-neutral cognitive pipeline seam** (ADR-0013): `AgentSession` consumes `CognitivePipeline`; `LangGraphPipeline` privately owns the compiled graph and remains the default until a separate parity-backed engine ADR. |
