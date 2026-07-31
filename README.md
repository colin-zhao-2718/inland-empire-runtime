# Inland Empire

> "There is a window in your mind. A dirty one. You're looking through it."

**Inland Empire** is a Disco Elysium-inspired stateful Agent Runtime — a
LangGraph pipeline that perceives content through 24 skill voices, activates
thoughts from a cabinet, recalls memories, grounds factual claims with web
search, and synthesises polyphonic responses. It supports two response modes:
expressive (cognitive graph) and investigative (Hybrid ReWOO planner with tool
execution). A deterministic governance layer enforces safety, budget, and tool
allowlists. Persistence side effects are separated from cognitive decisions via
an EffectIntent protocol. Consumable as a CLI, a Python library, or a browser
adapter.

The long-term shape is not "another chat website".  The runtime is meant to be
an embeddable narrative cognition engine.  Web, CLI, Codex-style agents,
OpenClaw, Discord, and other clients should stay thin adapters over the stable
`AgentSession.observe()` API.

## Current Shape

- **Agent**: `AgentSession.observe()` — effect-driven cognitive pipeline, no persistence writes
- **Effect System**: `EffectIntent` protocol decouples cognitive results from DB side effects; adapter applies effects under explicit save policy
- **CLI**: `ie observe`, `ie observe --save`, `ie status`, `ie thoughts`, `ie init`
- **Local HTTP adapter**: `ie serve` (browser extension kept out of the public repo)
- **Graph**: LangGraph StateGraph with conditional mode routing:
  - *Expressive*: safety → thought activation → reality gate → resonance → skill routing → execution → thought cabinet → synthesis
  - *Investigative*: plan → validate → execute (with tool registry) → evaluate evidence → grounded solve → synthesis
- **Tool Registry**: `ToolRegistry` with provider-configurable `search_web` (OpenRouter server-side web search by default) and `retrieve_memory`; budgeted, traceable execution harness
- **Storage**: `DATABASE_BACKEND=auto` — Postgres + pgvector when configured,
  SQLite + Chroma for local fallback
- **Provider routing**: bring-your-own-model — OpenAI-compatible or Anthropic
  protocols, configured via env vars or a provider JSON file
- **Stable live search**: OpenRouter server-side web search with Exa as the default engine (`OPENROUTER_WEB_ENGINE` can override it)

Thought activation preserves this boundary:

```text
runtime truth eligibility -> vector ranking within candidates -> runtime truth hydrate
```

## Offline Demo (provider-free)

Run the bounded Agent paths and the 18-case deterministic evaluation without
network access, API keys, or model downloads:

```bash
.venv/bin/python scripts/run_demo.py
.venv/bin/python scripts/run_evals.py
.venv/bin/pytest tests -q
```

The three demo scenes prove that expressive input avoids unnecessary planning,
investigative input uses a validated Hybrid ReWOO plan and parallel read tools,
and tool timeout produces a bounded recovery decision rather than an infinite
loop.

## Quick Start

```bash
# One-time setup
python -m venv .venv
.venv/bin/pip install -e .

# Initialise a persona
ie init --intellect 5 --psyche 4 --physique 2 --motorics 3

# Observe content through the cognitive pipeline
ie observe "I just got laid off from my job of 5 years"

# Pipe content from anywhere
echo "something strange is happening in the city" | ie observe
ie observe --json < article.txt

# Check persona state
ie status
ie thoughts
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
DATABASE_BACKEND=auto
  -> Postgres + pgvector if DATABASE_URL / POSTGRES_URL is healthy
  -> SQLite + Chroma if hosted storage is unavailable

DATABASE_BACKEND=sqlite
  -> force local SQLite + Chroma

DATABASE_BACKEND=postgres
  -> require Postgres + pgvector and fail fast if unavailable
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
`LLM_HEAVY_REASONING_*`).

Thought images use a local ComfyUI workflow by default; point
`LLM_IMAGE_MODEL_BASE_URL` at your ComfyUI server and set
`LLM_IMAGE_WORKFLOW_PATH` when using it.

## Runtime Data

Tracked source data: `data/source_data/`

### Copyright notice for `skill_dialogues.json`

`data/source_data/skill_dialogues.json` contains dialogue text from *Disco
Elysium*, © ZA/UM. It is included **only as demo/seed data for this
non-commercial research project**. All rights in the original text belong to
their respective owners. If you are a rights holder and want this data
removed, open an issue or contact the maintainer and it will be taken down
immediately. This project is not affiliated with or endorsed by ZA/UM.

Local runtime data (git-ignored): `data/database/`

Bootstrap runtime data explicitly (never automatic — costs money):

```bash
.venv/bin/python scripts/bootstrap_data.py --skip-reset
.venv/bin/python scripts/bootstrap_data.py --force-thought-rebuild
```

Postgres commands (require `DATABASE_URL`):

```bash
DATABASE_URL=... .venv/bin/python scripts/audit_postgres_runtime.py
DATABASE_URL=... .venv/bin/python scripts/bootstrap_postgres_data.py --embed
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
  agent.py            # AgentSession + ObservationResult (effect-aware)
  cli.py              # ie CLI
  main.py             # optional direct entry point
  core/               # LangGraph nodes, psyche model, state, dice, safety
    nodes/
      planning.py     # ReWOO planner + plan validator
      execution.py    # deterministic execution harness
      evidence.py     # evidence evaluation + grounded solver
  logic/              # thought cabinet, fact memory, skills router, response mode
  llm/                # provider routing, client, embeddings
  memory/             # pgvector / Chroma vector stores
  managers/           # AgentManager (cached session lifecycle)
  observability/      # logging, turn traces
  persistence/        # runtime_store boundary, SQLite + Postgres repos
    postgres/         # hosted Postgres + pgvector schema & runtime
    sqlite/           # local SQLite repositories
  persona/            # skill definitions library
  prompts/            # prompt templates for all nodes
  runtime/
    effects.py        # EffectIntent + EffectApplier protocol
  tools/
    base.py           # ExecutionBudget, Evidence, ToolResult, Tool protocol
    registry.py       # ToolRegistry — allowlist enforcement
    web_search.py     # WebSearchTool (OpenRouter; DuckDuckGo compatibility mode)
    memory.py         # RetrieveMemoryTool (user memory)
llm_providers/        # per-provider JSON configs
scripts/              # bootstrap, audit, parity commands
tests/                # pytest suite (192 tests)
data/
  source_data/        # tracked canonical seed assets (game thoughts, skill dialogues)
  database/           # ignored local runtime state
  logs/               # ignored date-stamped runtime logs
docs/                 # architecture & storage notes
```

## Testing

```bash
.venv/bin/pytest tests -q                         # full suite
.venv/bin/pytest tests/test_agent.py -q           # agent interface tests
find src/inland_empire scripts tests -name '*.py' -print | xargs .venv/bin/python -m py_compile
```

## Documentation

- [AGENTS.md](AGENTS.md) — project rules for coding agents
- [docs/runtime_architecture.md](docs/runtime_architecture.md) — cognitive pipeline details
- [docs/postgres_foundation.md](docs/postgres_foundation.md) — hosted storage boundary

> "Everything is going to be fine. For a while."
