# Environment Configuration

Single source of truth: `src/inland_empire/config.py` `ENV_CATALOG`.

Every environment variable the runtime reads is resolved through a getter in
`inland_empire/config.py`, except for two deliberately separate live readers:
`LLM_*` provider resolution (`llm/providers/chat.py`, owner
`llm.providers.chat`) and `DATABASE_BACKEND` (`persistence/runtime_store.py`,
owner `persistence.runtime_store`). Those readers are cataloged below for
discoverability but keep their own parsing.

Getters read the environment live on every call (no caching). `validate_all()`
reads every config-owned variable once and raises `ConfigError` on the first
invalid value, so misconfiguration fails loudly at load time (CLI `main()` and
GUI server startup).

## Catalog

| Name | Type | Default | Owner | Description |
|---|---|---|---|---|
| `LLM_HTTP_TIMEOUT_SECONDS` | float | `20` | llm_http_timeout_seconds | HTTP client timeout (seconds) for LLM chat/stream/embedding requests. |
| `LLM_OPERATION_TIMEOUT_SECONDS` | float | `25` | llm_operation_timeout_seconds | Wall-clock timeout (seconds) for a full LLM operation (with retries). |
| `PLANNER_TIMEOUT_SECONDS` | float | `30` | planner_timeout_seconds | Timeout (seconds) for the ReWOO planner's structured plan generation. |
| `WEB_SEARCH_PROVIDER` | str | `openrouter` | web_search_provider | Web search backend: 'openrouter' or 'duckduckgo' (stripped + lowered). |
| `OPENROUTER_WEB_ENGINE` | str | `exa` | openrouter_web_engine | Engine passed to OpenRouter's server-side web search tool. |
| `ENABLE_DYNAMIC_LORE_RAG` | bool | `False` | dynamic_lore_rag_enabled | Enable lore-RAG context for freeform skills ('1'/'true'/'yes' only). |
| `LLM_DYNAMIC_PLANNING` | bool | `False` | dynamic_planning_enabled | Enable LLM-driven plan generation ('1'/'true'/'yes' only). |
| `LLM_DYNAMIC_RESPONSE_MODE` | bool | `False` | dynamic_response_mode_enabled | Enable LLM response-mode classification ('1'/'true'/'yes' only). |
| `LLM_DYNAMIC_SKILL_ROUTING` | bool | `False` | dynamic_skill_routing_enabled | Enable LLM skill routing ('1'/'true'/'yes' only). |
| `SEARCH_TRUSTED_DOMAINS` | list[str] | `[]` | search_trusted_domains | Comma-separated extra domains treated as official during grounding. |
| `IE_LOG_DIR` | str | `data/logs` | log_dir | Directory where backend and trace logs are written. |
| `IE_LOG_MAX_BYTES` | int | `26214400` | log_max_bytes | Rotation size (bytes) per log file; bad values fall back to the default. |
| `IE_LOG_DATE` | str (nullable) | — | log_date | Optional date suffix for dated log filenames; defaults to today. |
| `IE_LLM_TRACE_MAX_CHARS` | int | `0` | llm_trace_max_chars | Max chars for LLM trace payloads (0 = untruncated); bad values fall back to 1200. |
| `IE_TRACE_MAX_CHARS` | int | `1200` | trace_max_chars | Max chars for non-LLM trace payloads; bad values fall back to 1200. |
| `IE_PERSONA_ID` | str | `cli-default` | persona_id | Default persona (user identity) selected by CLI and GUI adapters. |
| `IE_SERVE_PORT` | int | `8765` | serve_port | Port for the local 'ie serve' HTTP endpoint. |
| `IE_GUI_PORT` | int | `8766` | gui_port | Port for the local interactive GUI. |
| `LLM_PROVIDER` | str | `byom` | llm.providers.chat | Provider name label; selects the provider JSON file (<name>.json). |
| `LLM_PROTOCOL` | str | `openai` | llm.providers.chat | Wire protocol: 'openai' (default) or 'anthropic'. |
| `LLM_PROVIDER_CONFIG` | str | — | llm.providers.chat | Explicit path to the provider JSON config file. |
| `LLM_PROVIDER_CONFIG_DIR` | str | — | llm.providers.chat | Directory searched for <provider>.json provider config files. |
| `LLM_API_KEY` | str | — | llm.providers.chat | API key for the configured provider (highest-precedence key source). |
| `LLM_BASE_URL` | str | — | llm.providers.chat | Base URL for chat and embeddings when specific URLs are unset. |
| `LLM_CHAT_URL` | str | — | llm.providers.chat | Chat completions endpoint URL (takes precedence over LLM_BASE_URL). |
| `LLM_EMBEDDINGS_URL` | str | — | llm.providers.chat | Embeddings endpoint URL (takes precedence over LLM_BASE_URL). |
| `LLM_EMBEDDING_URL` | str | — | llm.providers.chat | Legacy alias for the embeddings endpoint URL. |
| `LLM_HEAVY_CHAT_MODEL` | str | — | llm.providers.chat | Model used for heavy (synthesis) chat calls. |
| `HEAVY_CHAT_MODEL` | str | — | llm.providers.chat | Legacy alias for the heavy chat model. |
| `LLM_FAST_CHAT_MODEL` | str | — | llm.providers.chat | Model used for fast (routing/classification) chat calls. |
| `FAST_CHAT_MODEL` | str | — | llm.providers.chat | Legacy alias for the fast chat model. |
| `LLM_EMBEDDING_MODEL` | str | — | llm.providers.chat | Model used for embedding vectors. |
| `EMBEDDING_MODEL` | str | — | llm.providers.chat | Legacy alias for the embedding model. |
| `LLM_VISION_MODEL` | str | — | llm.providers.chat | Model used for image-to-text vision calls. |
| `VISION_MODEL` | str | — | llm.providers.chat | Legacy alias for the vision model. |
| `LLM_IMAGE_MODEL` | str | — | llm.providers.chat | Model used for text-to-image generation. |
| `IMAGE_MODEL` | str | — | llm.providers.chat | Legacy alias for the image model. |
| `LLM_IMAGE_MODEL_BASE_URL` | str | `http://localhost:8188` | llm.providers.chat | Base URL for the image model (defaults to local ComfyUI). |
| `LLM_IMAGE_WORKFLOW_PATH` | str | — | llm.providers.chat | Path to the ComfyUI workflow JSON used for thought images. |
| `OPEN_ROUTER_API_KEY` | str | — | llm.providers.chat | OpenRouter API key (fallback when LLM_API_KEY is unset for openrouter). |
| `OPENROUTER_API_KEY` | str | — | llm.providers.chat | OpenRouter API key (fallback when LLM_API_KEY is unset for openrouter). |
| `OPENROUTER_HTTP_REFERER` | str | — | llm.providers.chat | OpenRouter HTTP-Referer header value (optional). |
| `OPENROUTER_APP_TITLE` | str | `Inland Empire` | llm.providers.chat | OpenRouter X-Title header value (defaults to 'Inland Empire'). |
| `LLM_CHAT_REASONING` | json | — | llm.providers.chat | JSON reasoning config applied to all chat models. |
| `LLM_REASONING` | json | — | llm.providers.chat | JSON reasoning config fallback applied to all chat models. |
| `LLM_FAST_CHAT_REASONING` | json | — | llm.providers.chat | JSON reasoning config for the fast chat model. |
| `LLM_FAST_REASONING` | json | — | llm.providers.chat | JSON reasoning config fallback for the fast chat model. |
| `LLM_HEAVY_CHAT_REASONING` | json | — | llm.providers.chat | JSON reasoning config for the heavy chat model. |
| `LLM_HEAVY_REASONING` | json | — | llm.providers.chat | JSON reasoning config fallback for the heavy chat model. |
| `LLM_CHAT_REASONING_EFFORT` | str | — | llm.providers.chat | Reasoning effort for all chat models. |
| `LLM_CHAT_REASONING_MAX_TOKENS` | int | — | llm.providers.chat | Reasoning max tokens for all chat models. |
| `LLM_CHAT_REASONING_EXCLUDE` | bool | — | llm.providers.chat | Exclude reasoning for all chat models. |
| `LLM_CHAT_REASONING_ENABLED` | bool | — | llm.providers.chat | Enable reasoning for all chat models. |
| `LLM_FAST_REASONING_EFFORT` | str | — | llm.providers.chat | Reasoning effort for the fast chat model. |
| `LLM_FAST_REASONING_MAX_TOKENS` | int | — | llm.providers.chat | Reasoning max tokens for the fast chat model. |
| `LLM_FAST_REASONING_EXCLUDE` | bool | — | llm.providers.chat | Exclude reasoning for the fast chat model. |
| `LLM_FAST_REASONING_ENABLED` | bool | — | llm.providers.chat | Enable reasoning for the fast chat model. |
| `LLM_HEAVY_REASONING_EFFORT` | str | — | llm.providers.chat | Reasoning effort for the heavy chat model. |
| `LLM_HEAVY_REASONING_MAX_TOKENS` | int | — | llm.providers.chat | Reasoning max tokens for the heavy chat model. |
| `LLM_HEAVY_REASONING_EXCLUDE` | bool | — | llm.providers.chat | Exclude reasoning for the heavy chat model. |
| `LLM_HEAVY_REASONING_ENABLED` | bool | — | llm.providers.chat | Enable reasoning for the heavy chat model. |
| `DATABASE_BACKEND` | str | `auto` | persistence.runtime_store | Storage backend ('auto'/'sqlite' select SQLite + Chroma; 'postgres' raises). |

## Notes

- **`DATABASE_BACKEND` single reader** — read and validated only in
  `persistence/runtime_store.py::configured_backend()`. Do not parse it
  anywhere else.
- **Secrets by reference** — provider JSON may supply the API key inline
  (`api_key`) or by reference (`api_key_env`, the name of an env var holding
  the key). Prefer the reference form so secrets never live in tracked JSON:

  ```json
  {
    "api_key_env": "IE_LLM_API_KEY",
    "fast_chat_model": "…",
    "heavy_chat_model": "…",
    "embedding_model": "…"
  }
  ```

  If `api_key_env` names an unset variable, the resolved key is an empty
  string (same as today's missing-key behavior).
