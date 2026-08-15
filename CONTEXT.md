# CONTEXT — Domain Vocabulary & Module Terms

Canonical vocabulary for this codebase. Architecture docs describe mechanics
(`docs/runtime_architecture.md`); this file pins names so humans and agents use
the same language. Add terms here when a concept gets a name in code or review;
do not invent synonyms.

## Domain Terms

- **observe turn** — one call to `AgentSession.observe()`: the full cognitive
  pipeline runs, an `ObservationResult` comes back. Reads always hydrate;
  writes are save-gated (`--save` / adapter persistence policy).
- **runtime truth** — the SQLite repositories behind `persistence.runtime_store`.
  The only authoritative state for thoughts/skills/memories. Chroma metadata is
  not runtime truth.
- **effect intent** (`EffectIntent`) — the only write channel. `observe()` never
  writes; it emits intents, and `EffectApplier.apply()` executes them
  transactionally (idempotency marker claimed inside the same transaction).
- **psyche snapshot** (`UserPsyche`) — per-turn structured capture of
  personality stats/skill counters, persisted by adapters.
- **research resonance** — thought *progress* (researching → internalized),
  advanced only through the atomic `advance_thought_research` effect.
  Distinct from activation.
- **thought activation** — turn-scoped "which thoughts speak this turn":
  runtime-truth eligibility → vector ranking within candidates → runtime-truth
  hydrate. Emits a turn-scoped event; never mutates the session inventory.
- **internalization event** — pending event created atomically by
  `advance_thought_research`; hydrated at the next observe turn, surfaced to
  the voices, acknowledged only when that turn is persisted.
- **carry-forward field** — a graph state field a node sets once that later
  nodes must not lose; the authoritative list is `core/state.CARRY_FORWARD_FIELDS`,
  parity-checked by `schemas/state.validate_carry_forward_schema_parity()`.
- **persona** — a named user identity (skills, thoughts, profile); `IE_PERSONA_ID`
  selects it; `demo` is ownership-guarded.
- **skill voice** — a skill's characteristic way of speaking; styled against the
  `skill_dialogues` corpus (lore).

## LLM Seam Terms

- **LLM transport** (`llm/transport.py`) — the single chat/stream HTTP client
  (`ConfiguredLLMClient`) plus the module-level facade functions
  (`generate_response`, `agenerate_response`) and its `_client` singleton.
  Provider protocol translation lives behind it, not inside it.
- **structured extraction** (`llm/structured.py`) — facade for schema-shaped
  LLM output (`extract_structured`, `agenerate_structured`, `agenerate_with_tools`)
  plus JSON schema instructions and lenient parsing.
- **provider adapter** (`llm/providers/`) — protocol-specific payload building
  and response normalization (currently Anthropic; OpenAI-shape is the default).
  `chat.py` is the config resolver (env/provider-JSON), not an adapter.
- **grounding** (`logic/grounding.py`) — pure trust-reranking of search results:
  domain normalization, official-domain candidates, source tiers, scoring.
  No I/O.
- **search transport** (`tools/web_search.py`) — DuckDuckGo / OpenRouter search
  HTTP plus the `asearch_web_queries` facade (search → grounding → context
  block). `WebSearchTool` is the agent-tool wrapper over the same facade.
- **image generation** (`logic/generate_thought_images.py`) — ComfyUI/API image
  generation and `generate_thought_image` (style-prefixed prompt, decode, save).
  Not an LLM concern: it lives under `logic/`, not `llm/`.

## Working Rules

- Prompt text lives in `src/inland_empire/prompts/`; nodes import it, they never
  inline it.
- Facade functions are the call surface; the `_client` singleton is patchable
  via module attribute (`monkeypatch.setattr(transport, "_client", fake)`).
- Deferred imports are acceptable to break cycles; module-level cycles are not.
- Config: env vars are read only through `inland_empire/config.py` getters
  (single home; `ENV_CATALOG` is the inventory). Provider JSON secrets prefer
  `api_key_env` references over inline `api_key`.
- Error codes live in `src/inland_empire/errors.py`; best-effort pipelines
  report degradation as typed outcomes (e.g. `MemoryPipelineOutcome`), never as
  exceptions to the turn-persistence caller.
- Ids crossing the effect seam are branded (`UserId`/`ThoughtId`,
  `typing.NewType`); rollout is incremental — extend the mypy `files` list as
  modules get branded.
- Model-visible ⟺ logged is a tested invariant
  (`tests/test_model_visible_logged.py`): provider HTTP bodies must equal the
  `chat_request` trace record.
- Loggers use `logging.getLogger(__name__)` (module-path convention);
  trace-file loggers in `observability/trace_logging.py` are the fixed exception.
- HTTP adapters are thin shells over `adapters/http_common.py`; observation
  shaping lives there, not in servers.
- One decision, one recorded reference: architecture decisions get a row in
  `docs/product_direction.md` §10 plus a `docs/adr/NNNN-*.md` record when they
  carry rationale/consequences; incident stories go to `docs/postmortem/`.
  Don't leave bare "decision YYYY-MM-DD" comments without a pointer.
