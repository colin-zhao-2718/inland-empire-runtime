# Agent Notes

This repo is a Disco Elysium-inspired cognitive agent runtime.  The public
interface is `AgentSession.observe()` — a pure function that runs the full
cognitive pipeline and returns an `ObservationResult`.  Adapters (CLI, future
MCP server) are thin layers that load context, call `observe()`, and persist
results.

## Current Runtime Boundaries

- Runtime call sites should import through
  `src/inland_empire/persistence/runtime_store.py`.
- Local-first: `DATABASE_BACKEND=auto` / `=sqlite` select SQLite + Chroma. The
  hosted Postgres backend was removed (decision 2026-08-14); `=postgres`
  raises. Do not re-add a hosted backend as a default.
- SQLite implementation lives under `src/inland_empire/persistence/sqlite/`;
  `persistence.runtime_store` re-exports its barrel explicitly (no facade
  layer, no dynamic `__getattr__` forwarding; see
  `tests/test_persistence_boundary.py`).
- Chroma is the vector layer under `data/database/chroma/`.
- Conversation search uses the derived SQLite `chat_messages_fts` index. Saved
  messages remain canonical; hydrate search hits from runtime truth. Rebuilds
  are explicit via bootstrap or `scripts/rebuild_conversation_fts.py`.
- Normal semantic-memory extraction must stage through `memory_candidates` and
  the typed write policy. Do not call the low-level canonical merge primitive
  from adapters or cognitive nodes. Pending/rejected candidates never enter
  snapshots. Temporary relational state belongs in `current_relational_state`
  with a TTL, not in durable profile memory.
- Saved turns atomically enqueue `memory_maintenance_jobs`; adapters must never
  run post-persist extraction inline. Drain jobs through
  `scripts/run_memory_maintenance.py`. Preserve lease recovery, per-persona
  ordering, bounded retries, and dead-letter visibility.
- Runtime data under `data/database/` is local, generated, and not tracked.
- Source seed data under `data/source_data/` is tracked and canonical input.
- Bootstrap and embedding rebuilds must stay explicit and must not run on app
  startup.

## Agent Interface

- `src/inland_empire/agent.py` — `AgentSession` + `ObservationResult`.  The cognitive engine.
  `observe()` takes content + optional context (chat history, memory context,
  last-turn intents, source metadata).  It never executes durable persistence
  writes itself (LLM/web I/O happen inside; writes are emitted as
  `EffectIntent`s for the adapter to apply).  Returns structured result with a
  psyche snapshot for the caller to persist.
- `src/inland_empire/cognitive/contracts.py` — framework-neutral pipeline
  contract and shared state semantics. `LangGraphPipeline` is the current
  default and privately owns the compiled graph; `PlainPythonPipeline` is the
  explicit parity/development engine. Do not expose LangGraph types
  from `AgentSession`, psyche models, memory, persistence, or adapters; only the
  adapter and transitional `core/graph.py` may import LangGraph.
- `COGNITIVE_PIPELINE_ENGINE` is validated (`langgraph` or `plain`) and defaults
  to `langgraph`. Both engines must reuse `cognitive.routing` and
  `CognitiveRunAccumulator`; do not fork node business logic.
- `src/inland_empire/managers/agent_manager.py` — `AgentManager`.  Cached session lifecycle.
  Bootstraps personas from storage, repairs thought narratives from definitions,
  syncs vector trigger indices.

## Thought / Vector Rules

- Thought activation must keep this boundary:
  `runtime truth eligibility -> vector ranking within candidates -> runtime truth hydrate`.
- Research resonance (thought progress) keeps its own boundary:
  `runtime truth list researching ids -> deterministic trigger match -> runtime truth hydrate`
  and advances ONLY through the atomic `advance_thought_research` effect.
- Thought `progress`/`state` have a single writer: the atomic effect. Snapshots
  (`update_user_thoughts` / `sync_user_thought_runtime_payloads`) may insert new
  rows but must never overwrite existing `progress`/`state`/`is_activatable`.
- `thought_definitions` is canonical for game-seeded thought content.
- `user_thought_triggers` is a routing index for currently owned, activatable thoughts.
- `thought_reference_corpus` is a game-seeded reference corpus used for bootstrap,
  audit, and future reference workflows.
- `skill_dialogues` is the style/lore reference corpus for skill voice lookup.
- `thought_triggers` is legacy compatibility/debug only. Do not make it runtime truth.
- Do not treat Chroma metadata as authoritative runtime truth.

## Provider / Data Readiness

- `LLM_PROVIDER` and provider JSON files determine chat and embedding endpoints.
- Bootstrap stores an embedding fingerprint in runtime metadata and vector
  collection/table metadata.
- A fingerprint mismatch is advisory: operations continue, but `/health` reports
  `runtime_data.status=needs_bootstrap`.
- Do not auto-rebuild runtime data. Rebuilds can cost money and should be
  explicit.

## CLI

```bash
ie init [--intellect N] [--psyche N] [--physique N] [--motorics N]
ie observe "text" [--save] [--json] [--source <platform>]
ie status
ie thoughts
```

- `ie observe` (default): ephemeral — graph runs, output printed, nothing saved.
- `ie observe --save`: persisted — messages/thoughts/skills written to storage.
- `IE_PERSONA_ID` env var selects the persona (defaults to `cli-default`).

## Development Commands

```bash
.venv/bin/python
.venv/bin/pytest tests -q
.venv/bin/ruff check src tests
.venv/bin/mypy                     # incremental: seam modules only (pyproject [tool.mypy] files)
.venv/bin/vulture src --min-confidence 80
find src/inland_empire scripts tests -name '*.py' -print | xargs .venv/bin/python -m py_compile
scripts/verify_all.sh              # all local gates at once (mirrors CI)
.venv/bin/python scripts/bootstrap_data.py --skip-reset
.venv/bin/python scripts/bootstrap_data.py --force-thought-rebuild
```

## Change Policy

- Keep changes aligned with the existing graph/psyche/state structure.
- Do not delete or reset local runtime databases unless the task explicitly asks.
- Do not silently change provider config, API keys, or local `.env` behavior.
- Preserve local dev support for Ollama + SQLite + Chroma.
- For production work, prefer adding clean boundaries over hard-coding a deployment host.
- The `AgentSession.observe()` contract is the stable API boundary — adapters
  (CLI, MCP, and future thin adapters) consume it, they don't bypass it.
