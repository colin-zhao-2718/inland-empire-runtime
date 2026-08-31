# Inland Empire

**Language / 语言**: [English](README.md) · [中文](README.zh.md)

> "There is a window in your mind. A dirty one. You're looking through it."

**Inland Empire** is an open-source narrative journal engine: your experiences
awaken different inner voices, and thoughts grow and internalize over days and
weeks.

Give it a post, a comment, or a diary entry — 24 skill voices respond in a
polyphonic chorus, and thoughts you own can be activated by what you write and
resonate with your life over time. It is *performance, not analysis*: the
voices react, judge, and whisper; they never diagnose you.

Under the hood it is a stateful cognitive runtime behind a framework-neutral
pipeline contract. LangGraph remains the default and an explicit plain-Python
parity engine exercises the same nodes. The runtime includes a deterministic
safety/governance layer, two response modes (expressive and
investigative), memory recall, and optional web grounding for factual claims.
Persistence side effects are separated from cognitive decisions via an
`EffectIntent` protocol. `AgentSession.observe()` is the stable cognitive
engine API; adapters normally call the `AgentRuntime.observe()` orchestration
boundary (context hydration + save-gated effect application). See
[docs/product_direction.md](docs/product_direction.md) for the full product
direction.

## Current Shape

- **Agent**: `AgentSession.observe()` — effect-driven cognitive pipeline, no persistence writes
- **Effect System**: `EffectIntent` protocol decouples cognitive results from DB side effects; adapter applies effects under explicit save policy
- **CLI**: `ie gui`, `ie demo`, `ie observe`, `ie observe --save`, `ie status`, `ie thoughts`, `ie init`
- **Local HTTP adapters**: `ie gui` (interactive reference experience), `ie serve` (HTTP endpoint for the legacy browser extension — the extension itself is local-only and no longer maintained)
- **Cognitive pipeline**: framework-neutral `CognitivePipeline`; the current
  default adapter is a LangGraph StateGraph with conditional mode routing;
  `COGNITIVE_PIPELINE_ENGINE=plain` selects the parity engine:
  - *Expressive*: safety → thought activation → reality gate → resonance → skill routing → execution → thought cabinet → synthesis
  - *Investigative*: plan → validate → execute (with tool registry) → evaluate evidence → grounded solve → synthesis
- **Tool Registry**: `ToolRegistry` with provider-configurable `search_web` (OpenRouter server-side web search by default) and `retrieve_memory`; budgeted, traceable execution harness
- **Storage**: local-first — SQLite + Chroma (`DATABASE_BACKEND=auto` / `=sqlite`; the hosted Postgres backend was removed)
- **Provider routing**: bring-your-own-model — OpenAI-compatible or Anthropic
  protocols, configured via env vars or a provider JSON file
- **Stable live search**: OpenRouter server-side web search with Exa as the default engine (`OPENROUTER_WEB_ENGINE` can override it)

Thought activation preserves this boundary:

```text
runtime truth eligibility -> vector ranking within candidates -> runtime truth hydrate
```

## Interactive GUI

The fastest way to *feel* the engine is the local interactive GUI — a single
command starts a local server and opens the browser:

```bash
ie gui
```

A dark three-panel interface: write a journal entry, watch the skill voices
roll dice and react, and see the thought cabinet evolve in the sidebar
(progress bars, cross-day internalization notices, skill counters). Submits
save by default (toggle in the sidebar) so the long-horizon loop runs for
real; a "使用演示人格" button seeds the year-old demo persona in one click.
Uses your configured LLM provider for real responses.

## Offline Demo (provider-free)

Two layers, both fully offline (no network access, API keys, or model
downloads):

1. **Reference experience — `ie demo`.** Seeds a demo persona that has
   "lived for a year" (a discovered thought, an ~80% researched thought, an
   already-internalized thought, a memory history, and real skill usage
   stats), then runs a scripted three-day tour: a journal entry resonates
   with the researching thought (+1 progress), it internalizes on day two,
   and the cross-day event is surfaced and acknowledged on day three.

   ```bash
   ie demo
   ```

2. **Bounded Agent paths + deterministic eval.**

   ```bash
   .venv/bin/python scripts/run_demo.py
   .venv/bin/python scripts/run_evals.py
   .venv/bin/pytest tests -q
   ```

The three bounded scenes prove that expressive input avoids unnecessary
planning, investigative input uses a validated Hybrid ReWOO plan and parallel
read tools, and tool timeout produces a bounded recovery decision rather than
an infinite loop.

## Quick Start

```bash
# One-time setup (uv installs Python 3.12 + all deps, including dev tools)
uv sync --group dev

# Initialise a persona
uv run ie init --intellect 5 --psyche 4 --physique 2 --motorics 3

# Observe content through the cognitive pipeline
uv run ie observe "I just got laid off from my job of 5 years"

# Pipe content from anywhere
echo "something strange is happening in the city" | uv run ie observe
uv run ie observe --json < article.txt

# Check persona state
uv run ie status
uv run ie thoughts
```

### Image Context

The local adapter sends the first post image URL as `image_url` and up to three
candidate URLs as `image_urls`.  The server currently describes the first image
before calling `observe()`:

```text
[附图中显示：<vision summary / OCR>] <post text>
```

Image description uses the configured `vision_model`. If the image URL is not
reachable, or the provider call fails, the server silently falls back to
text-only observation.

## Runtime Modes

```text
DATABASE_BACKEND=auto    -> local SQLite + Chroma (default)
DATABASE_BACKEND=sqlite -> force local SQLite + Chroma
DATABASE_BACKEND=postgres -> rejected: the hosted Postgres backend was removed
```

## Configuration

The runtime is provider-agnostic — bring your own API key, endpoint, and model
names. Two wire protocols are supported:

| Protocol | When to use | Default endpoint |
|----------|-------------|------------------|
| `openai` | OpenAI, OpenRouter, Together, Groq, vLLM, local Ollama (`http://localhost:11434/v1`) | `https://api.openai.com/v1/chat/completions` |
| `anthropic` | Anthropic Messages API and compatible proxies | `https://api.anthropic.com/v1/messages` |

Minimal environment setup (OpenAI-compatible):

```text
LLM_PROVIDER=byom
LLM_PROTOCOL=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-key
LLM_FAST_CHAT_MODEL=gpt-4.1-mini
LLM_HEAVY_CHAT_MODEL=gpt-4.1
LLM_EMBEDDING_MODEL=text-embedding-3-large
LLM_VISION_MODEL=gpt-4.1-mini
LLM_IMAGE_MODEL=gpt-image-1
```

For Anthropic:

```text
LLM_PROVIDER=byom
LLM_PROTOCOL=anthropic
LLM_BASE_URL=https://api.anthropic.com
LLM_API_KEY=your-key
LLM_FAST_CHAT_MODEL=claude-sonnet-4-5
LLM_HEAVY_CHAT_MODEL=claude-sonnet-4-5
```

Anthropic has no embeddings API, so set `LLM_EMBEDDINGS_URL` to any
OpenAI-compatible embeddings endpoint (for example a local Ollama server), or
keep the local embedding fallback configured.

Configuration can also live in a JSON file (see
[`llm_providers/byom.example.json`](llm_providers/byom.example.json)):

```text
LLM_PROVIDER_CONFIG=llm_providers/byom.json
```

All values are also overridable individually with `LLM_*` environment
variables (`LLM_CHAT_URL`, `LLM_EMBEDDINGS_URL`, `LLM_FAST_CHAT_MODEL`,
`LLM_HEAVY_CHAT_MODEL`, `LLM_EMBEDDING_MODEL`, `LLM_VISION_MODEL`,
`LLM_IMAGE_MODEL`, `LLM_REASONING` / `LLM_FAST_REASONING_*` /
`LLM_HEAVY_REASONING_*`). Provider JSON can supply the API key inline
(`api_key`) or **by reference** (`api_key_env`: the name of an env var holding
the key) — prefer the reference form so secrets never live in tracked files.

The complete environment-variable inventory (name, type, default, owner) lives
in [docs/env_config.md](docs/env_config.md), generated from
`src/inland_empire/config.py`'s `ENV_CATALOG` — it is the single source of
truth, this section is only the quick path.

Thought images use a local ComfyUI workflow by default; point
`LLM_IMAGE_MODEL_BASE_URL` at your ComfyUI server and set
`LLM_IMAGE_WORKFLOW_PATH` when using it.

## Runtime Data

Tracked source data: `data/source_data/`

### Clean-room voice pack (default)

The default experience ships with an **original voice pack**
(`src/inland_empire/lore/data/original_voice_pack.json`, packaged with the
wheel): 24 skill voices with original
system prompts, lore descriptions, and sample lines. It contains no Disco
Elysium text or proper nouns. See [docs/clean_room_audit.md](docs/clean_room_audit.md)
for the full copyright audit and remaining distribution gates.

### Optional third-party corpus (user-imported)

`data/source_data/skill_dialogues.json` contains dialogue text from *Disco
Elysium*, © ZA/UM, and `data/source_data/images/` contains game-derived
thought images. They are **optional** demo/seed material: the runtime degrades
gracefully when they are absent. To distribute or run without them:

```bash
.venv/bin/python scripts/export_original_corpus.py
```

This moves both into `data/original/` (untracked). To re-import, move them
back and re-run `scripts/bootstrap_data.py`. If you are a rights holder and
want this data removed, open an issue or contact the maintainer and it will
be taken down immediately. This project is not affiliated with or endorsed by
ZA/UM.

Local runtime data (git-ignored): `data/database/`

Bootstrap runtime data explicitly (never automatic — costs money):

```bash
.venv/bin/python scripts/bootstrap_data.py --skip-reset
.venv/bin/python scripts/bootstrap_data.py --force-thought-rebuild
```

## Observability

`ie serve` and `ie observe` configure date-stamped local logs under
`data/logs/`:

```text
backend-YYYY-MM-DD.log
llm_calls-YYYY-MM-DD.log
tool_calls-YYYY-MM-DD.log
vector_search-YYYY-MM-DD.log
```

`llm_calls-YYYY-MM-DD.log` records every LLM call made through the runtime LLM
client, including graph calls from safety, routing, skill execution, reality,
and synthesis.  Each request/response pair includes:

```text
request_id  # one observe turn, shared by all LLM calls in that turn
call_id     # one provider call, shared by its request/response/error logs
provider, model, temperature, max_tokens
messages / tools / response_format
full provider response and usage
```

Vision calls used by the browser adapter are also logged as
`vision_request`, `vision_response`, and `vision_error`.  Local image logs record
the path and media type, not base64 image bytes.

Log completeness is a **tested invariant**, not a convention:
`tests/test_model_visible_logged.py` pins that the HTTP body actually sent to a
provider equals the `chat_request` trace record ("model-visible ⟺ logged").

Useful logging environment variables:

```text
IE_LOG_DIR=data/logs
IE_LOG_MAX_BYTES=26214400
IE_LLM_TRACE_MAX_CHARS=0   # 0 = full LLM input/output; current default
IE_TRACE_MAX_CHARS=1200    # non-LLM trace truncation
IE_LOG_DATE=2026-06-14     # optional override for deterministic tests
```

## Repository Map

```text
src/inland_empire/
  agent.py            # AgentSession + ObservationResult (effect-aware cognitive engine)
  cli.py              # ie CLI (thin adapter over adapters/ + AgentRuntime)
  main.py             # optional direct entry point (python -m inland_empire.main)
  config.py           # single home for env reads: typed getters + ENV_CATALOG
  errors.py           # stable machine-routable error codes (InlandEmpireError)
  types.py            # branded ids (UserId / ThoughtId) for seam-crossing values
  adapters/           # HTTP adapter shared logic (observe orchestration, payload shaping, vision)
  cognitive/          # shared contracts/routing/accumulator + LangGraph/plain engines
  core/               # transitional graph builder + nodes, psyche model, dice, safety
    nodes/
      planning.py     # ReWOO planner + plan validator
      execution.py    # deterministic execution harness
      evidence.py     # evidence evaluation + grounded solver
      cognition.py    # skill chorus, safety skill policy
      narrative.py    # voice synthesis
  logic/              # thought cabinet, fact memory, skills router (skill-selection owner),
                      #   response mode, grounding (pure trust reranking), weather
  llm/
    transport.py      # chat transport + _client singleton + facade functions
    structured.py     # schema-shaped extraction + tool calling
    local_embedding.py# embedding function + fingerprint
    providers/        # chat.py (config resolver), anthropic.py (payload/normalization)
  memory/             # Chroma vector store
  managers/           # AgentManager (cached session lifecycle)
  observability/      # logging config, trace files, turn traces (pure renderers)
  persistence/
    runtime_store.py  # explicit runtime-truth boundary (re-exports the SQLite barrel)
    sqlite/           # focused local SQLite repositories
  persona/            # skill definitions library
  prompts/            # prompt templates for all nodes
  runtime/
    effects.py        # EffectIntent + EffectApplier (atomic advance_thought_research)
    agent_runtime.py  # AgentRuntime orchestration seam (hydrate → observe → save-gated apply)
    readiness.py      # /health readiness probes
  schemas/            # pydantic single source: initial state + response analysis
  tools/              # ToolRegistry; web_search.py (search transport + asearch_web_queries);
                      #   memory.py (RetrieveMemoryTool)
  lore/               # lore store + clean-room voice pack data
  demo/               # offline demo persona + scripted reference tour
  gui/                # stdlib HTTP GUI server + static page
llm_providers/        # per-provider JSON configs (secrets by reference: api_key_env)
scripts/              # bootstrap, audit, evals, verify_all.sh, assets/ (ComfyUI workflow)
tests/                # pytest suite — incl. guardrail + invariant tests
data/
  source_data/        # tracked canonical seed assets (game thoughts, skill dialogues)
  database/           # ignored local runtime state (SQLite + Chroma)
docs/                 # product direction, runtime architecture, ADRs, postmortem,
                      #   env catalog, system flowchart
.github/workflows/    # CI: pytest + ruff + mypy + vulture + wheel build
```

## Testing

```bash
scripts/verify_all.sh                             # all local gates at once (mirrors CI)
.venv/bin/python scripts/run_memory_maintenance.py # drain durable memory jobs
.venv/bin/pytest tests -q                         # full suite
.venv/bin/pytest tests/test_agent.py -q           # agent interface tests
.venv/bin/ruff check src tests                    # lint (config in pyproject.toml)
.venv/bin/mypy                                    # incremental type check of seam modules
.venv/bin/vulture src --min-confidence 80         # dead-code gate (zero-whitelist baseline)
```

CI (`.github/workflows/ci.yml`) runs the same gates on every push/PR; local
pre-commit hooks (`.pre-commit-config.yaml`) keep staged changes lint-clean.

## Documentation

- [AGENTS.md](AGENTS.md) — project rules for coding agents
- [CONTEXT.md](CONTEXT.md) — domain vocabulary & module terms (single language for humans and agents)
- [docs/product_direction.md](docs/product_direction.md) — product positioning & direction decisions
- [docs/runtime_architecture.md](docs/runtime_architecture.md) — cognitive pipeline details
- [docs/memory_runtime_and_pipeline_decoupling_spec.md](docs/memory_runtime_and_pipeline_decoupling_spec.md) — memory-runtime roadmap and LangGraph isolation plan
- [docs/env_config.md](docs/env_config.md) — environment-variable catalog (single source of truth)
- [docs/adr/](docs/adr/) — architectural decision records
- [docs/postmortem/](docs/postmortem/) — incident stories
- [docs/system_flowchart.md](docs/system_flowchart.md) — complete runtime flow diagram

> "Everything is going to be fine. For a while."
