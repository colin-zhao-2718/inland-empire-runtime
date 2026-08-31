"""Single home for environment-variable reads and coercion.

Every environment variable the runtime reads is resolved through a getter here,
except for two deliberately separate live readers:

- ``LLM_*`` provider resolution (URLs, keys, models, reasoning) stays in
  ``inland_empire.llm.providers.chat``, which owns the provider-JSON precedence
  rules. Its env vars are cataloged here under ``"owner": "llm.providers.chat"``.
- ``DATABASE_BACKEND`` stays in ``inland_empire.persistence.runtime_store``
  (single live reader), cataloged here under ``"owner": "persistence.runtime_store"``.

Getters read the environment live on every call (no caching) so tests can
monkeypatch the environment at runtime, matching the DSH convention of
per-call resolution. ``validate_all()`` reads every var once and raises
``ConfigError`` on the first invalid value so misconfiguration fails loudly at
load time.
"""

from __future__ import annotations

import os

TRUE_VALUES = {"1", "true", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "no", "n", "off"}
# The dynamic feature flags use a narrower truthy set: only "1"/"true"/"yes"
# enable them, and anything else silently disables (current behavior).
DYNAMIC_TRUTHY_VALUES = {"1", "true", "yes"}

DEFAULT_LOG_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_GUI_PORT = 8766


class ConfigError(RuntimeError):
    """Raised when an environment variable holds an unparseable value."""


# ---------------------------------------------------------------------------
# Typed coercion helpers
# ---------------------------------------------------------------------------


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ConfigError(f"{name} must be a boolean value, got {raw!r}")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a float, got {raw!r}") from exc


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


# ---------------------------------------------------------------------------
# Timeouts
# ---------------------------------------------------------------------------


def llm_http_timeout_seconds() -> float:
    return _env_float("LLM_HTTP_TIMEOUT_SECONDS", 20.0)


def llm_operation_timeout_seconds() -> float:
    return _env_float("LLM_OPERATION_TIMEOUT_SECONDS", 25.0)


def planner_timeout_seconds() -> float:
    return _env_float("PLANNER_TIMEOUT_SECONDS", 30.0)


def memory_maintenance_timeout_seconds() -> float:
    return _env_float("MEMORY_MAINTENANCE_TIMEOUT_SECONDS", 30.0)


def memory_maintenance_lease_seconds() -> float:
    return _env_float("MEMORY_MAINTENANCE_LEASE_SECONDS", 60.0)


def memory_maintenance_max_attempts() -> int:
    return _env_int("MEMORY_MAINTENANCE_MAX_ATTEMPTS", 3)


def memory_maintenance_retry_base_seconds() -> float:
    return _env_float("MEMORY_MAINTENANCE_RETRY_BASE_SECONDS", 5.0)


def cognitive_pipeline_engine() -> str:
    value = os.getenv("COGNITIVE_PIPELINE_ENGINE", "langgraph").strip().lower()
    if value not in {"langgraph", "plain"}:
        raise ConfigError(
            "COGNITIVE_PIPELINE_ENGINE must be 'langgraph' or 'plain', "
            f"got {value!r}"
        )
    return value


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------


def web_search_provider() -> str:
    return os.getenv("WEB_SEARCH_PROVIDER", "openrouter").strip().lower()


def openrouter_web_engine() -> str:
    return _env_str("OPENROUTER_WEB_ENGINE", "exa")


# ---------------------------------------------------------------------------
# Dynamic feature flags
# ---------------------------------------------------------------------------


def _dynamic_flag_enabled(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in DYNAMIC_TRUTHY_VALUES


def dynamic_lore_rag_enabled() -> bool:
    return _dynamic_flag_enabled("ENABLE_DYNAMIC_LORE_RAG")


def dynamic_planning_enabled() -> bool:
    return _dynamic_flag_enabled("LLM_DYNAMIC_PLANNING")


def dynamic_response_mode_enabled() -> bool:
    return _dynamic_flag_enabled("LLM_DYNAMIC_RESPONSE_MODE")


def dynamic_skill_routing_enabled() -> bool:
    return _dynamic_flag_enabled("LLM_DYNAMIC_SKILL_ROUTING")


# ---------------------------------------------------------------------------
# Search trust
# ---------------------------------------------------------------------------


def search_trusted_domains() -> list[str]:
    extra = os.getenv("SEARCH_TRUSTED_DOMAINS", "").strip()
    if not extra:
        return []
    return [d.strip().lower() for d in extra.split(",") if d.strip()]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def log_dir() -> str:
    return _env_str("IE_LOG_DIR", "data/logs")


def log_max_bytes() -> int:
    # Current behavior deliberately falls back to the default on a bad value
    # rather than raising (preserved exactly).
    try:
        return int(os.getenv("IE_LOG_MAX_BYTES", str(DEFAULT_LOG_MAX_BYTES)))
    except ValueError:
        return DEFAULT_LOG_MAX_BYTES


def log_date() -> str | None:
    return os.getenv("IE_LOG_DATE")


def llm_trace_max_chars() -> int:
    # Current behavior falls back to 1200 on a bad value (preserved exactly).
    raw = os.getenv("IE_LLM_TRACE_MAX_CHARS", "0")
    try:
        return int(raw)
    except ValueError:
        return 1200


def trace_max_chars() -> int:
    # Current behavior falls back to 1200 on a bad value (preserved exactly).
    raw = os.getenv("IE_TRACE_MAX_CHARS", "1200")
    try:
        return int(raw)
    except ValueError:
        return 1200


# ---------------------------------------------------------------------------
# Persona and serving
# ---------------------------------------------------------------------------


def persona_id() -> str:
    return _env_str("IE_PERSONA_ID", "cli-default")


def serve_port() -> int:
    return _env_int("IE_SERVE_PORT", 8765)


def gui_port() -> int:
    return _env_int("IE_GUI_PORT", DEFAULT_GUI_PORT)


# ---------------------------------------------------------------------------
# Validation and catalog
# ---------------------------------------------------------------------------

_GETTERS: tuple = (
    llm_http_timeout_seconds,
    llm_operation_timeout_seconds,
    planner_timeout_seconds,
    memory_maintenance_timeout_seconds,
    memory_maintenance_lease_seconds,
    memory_maintenance_max_attempts,
    memory_maintenance_retry_base_seconds,
    cognitive_pipeline_engine,
    web_search_provider,
    openrouter_web_engine,
    dynamic_lore_rag_enabled,
    dynamic_planning_enabled,
    dynamic_response_mode_enabled,
    dynamic_skill_routing_enabled,
    search_trusted_domains,
    log_dir,
    log_max_bytes,
    log_date,
    llm_trace_max_chars,
    trace_max_chars,
    persona_id,
    serve_port,
    gui_port,
)


def validate_all() -> None:
    """Read every env var this module owns once; raise on the first bad value."""
    for getter in _GETTERS:
        getter()


ENV_CATALOG: dict[str, dict] = {
    "LLM_HTTP_TIMEOUT_SECONDS": {
        "name": "LLM_HTTP_TIMEOUT_SECONDS",
        "type": "float",
        "default": 20,
        "description": "HTTP client timeout (seconds) for LLM chat/stream/embedding requests.",
        "getter": "llm_http_timeout_seconds",
    },
    "LLM_OPERATION_TIMEOUT_SECONDS": {
        "name": "LLM_OPERATION_TIMEOUT_SECONDS",
        "type": "float",
        "default": 25,
        "description": "Wall-clock timeout (seconds) for a full LLM operation (with retries).",
        "getter": "llm_operation_timeout_seconds",
    },
    "PLANNER_TIMEOUT_SECONDS": {
        "name": "PLANNER_TIMEOUT_SECONDS",
        "type": "float",
        "default": 30,
        "description": "Timeout (seconds) for the ReWOO planner's structured plan generation.",
        "getter": "planner_timeout_seconds",
    },
    "MEMORY_MAINTENANCE_TIMEOUT_SECONDS": {
        "name": "MEMORY_MAINTENANCE_TIMEOUT_SECONDS",
        "type": "float",
        "default": 30,
        "description": "Hard worker budget for one memory-maintenance job.",
        "getter": "memory_maintenance_timeout_seconds",
    },
    "MEMORY_MAINTENANCE_LEASE_SECONDS": {
        "name": "MEMORY_MAINTENANCE_LEASE_SECONDS",
        "type": "float",
        "default": 60,
        "description": "SQLite worker lease duration before restart recovery.",
        "getter": "memory_maintenance_lease_seconds",
    },
    "MEMORY_MAINTENANCE_MAX_ATTEMPTS": {
        "name": "MEMORY_MAINTENANCE_MAX_ATTEMPTS",
        "type": "int",
        "default": 3,
        "description": "Maximum durable attempts before a maintenance job is dead.",
        "getter": "memory_maintenance_max_attempts",
    },
    "MEMORY_MAINTENANCE_RETRY_BASE_SECONDS": {
        "name": "MEMORY_MAINTENANCE_RETRY_BASE_SECONDS",
        "type": "float",
        "default": 5,
        "description": "Base delay for exponential maintenance retry backoff.",
        "getter": "memory_maintenance_retry_base_seconds",
    },
    "COGNITIVE_PIPELINE_ENGINE": {
        "name": "COGNITIVE_PIPELINE_ENGINE",
        "type": "str",
        "default": "langgraph",
        "description": "Cognitive pipeline implementation: 'langgraph' or explicit development 'plain'.",
        "getter": "cognitive_pipeline_engine",
    },
    "WEB_SEARCH_PROVIDER": {
        "name": "WEB_SEARCH_PROVIDER",
        "type": "str",
        "default": "openrouter",
        "description": "Web search backend: 'openrouter' or 'duckduckgo' (stripped + lowered).",
        "getter": "web_search_provider",
    },
    "OPENROUTER_WEB_ENGINE": {
        "name": "OPENROUTER_WEB_ENGINE",
        "type": "str",
        "default": "exa",
        "description": "Engine passed to OpenRouter's server-side web search tool.",
        "getter": "openrouter_web_engine",
    },
    "ENABLE_DYNAMIC_LORE_RAG": {
        "name": "ENABLE_DYNAMIC_LORE_RAG",
        "type": "bool",
        "default": False,
        "description": "Enable lore-RAG context for freeform skills ('1'/'true'/'yes' only).",
        "getter": "dynamic_lore_rag_enabled",
    },
    "LLM_DYNAMIC_PLANNING": {
        "name": "LLM_DYNAMIC_PLANNING",
        "type": "bool",
        "default": False,
        "description": "Enable LLM-driven plan generation ('1'/'true'/'yes' only).",
        "getter": "dynamic_planning_enabled",
    },
    "LLM_DYNAMIC_RESPONSE_MODE": {
        "name": "LLM_DYNAMIC_RESPONSE_MODE",
        "type": "bool",
        "default": False,
        "description": "Enable LLM response-mode classification ('1'/'true'/'yes' only).",
        "getter": "dynamic_response_mode_enabled",
    },
    "LLM_DYNAMIC_SKILL_ROUTING": {
        "name": "LLM_DYNAMIC_SKILL_ROUTING",
        "type": "bool",
        "default": False,
        "description": "Enable LLM skill routing ('1'/'true'/'yes' only).",
        "getter": "dynamic_skill_routing_enabled",
    },
    "SEARCH_TRUSTED_DOMAINS": {
        "name": "SEARCH_TRUSTED_DOMAINS",
        "type": "list[str]",
        "default": [],
        "description": "Comma-separated extra domains treated as official during grounding.",
        "getter": "search_trusted_domains",
    },
    "IE_LOG_DIR": {
        "name": "IE_LOG_DIR",
        "type": "str",
        "default": "data/logs",
        "description": "Directory where backend and trace logs are written.",
        "getter": "log_dir",
    },
    "IE_LOG_MAX_BYTES": {
        "name": "IE_LOG_MAX_BYTES",
        "type": "int",
        "default": 26214400,
        "description": "Rotation size (bytes) per log file; bad values fall back to the default.",
        "getter": "log_max_bytes",
    },
    "IE_LOG_DATE": {
        "name": "IE_LOG_DATE",
        "type": "str (nullable)",
        "default": None,
        "description": "Optional date suffix for dated log filenames; defaults to today.",
        "getter": "log_date",
    },
    "IE_LLM_TRACE_MAX_CHARS": {
        "name": "IE_LLM_TRACE_MAX_CHARS",
        "type": "int",
        "default": 0,
        "description": "Max chars for LLM trace payloads (0 = untruncated); bad values fall back to 1200.",
        "getter": "llm_trace_max_chars",
    },
    "IE_TRACE_MAX_CHARS": {
        "name": "IE_TRACE_MAX_CHARS",
        "type": "int",
        "default": 1200,
        "description": "Max chars for non-LLM trace payloads; bad values fall back to 1200.",
        "getter": "trace_max_chars",
    },
    "IE_PERSONA_ID": {
        "name": "IE_PERSONA_ID",
        "type": "str",
        "default": "cli-default",
        "description": "Default persona (user identity) selected by CLI and GUI adapters.",
        "getter": "persona_id",
    },
    "IE_SERVE_PORT": {
        "name": "IE_SERVE_PORT",
        "type": "int",
        "default": 8765,
        "description": "Port for the local 'ie serve' HTTP endpoint.",
        "getter": "serve_port",
    },
    "IE_GUI_PORT": {
        "name": "IE_GUI_PORT",
        "type": "int",
        "default": 8766,
        "description": "Port for the local interactive GUI.",
        "getter": "gui_port",
    },
    # -- LLM provider resolution (owner: llm.providers.chat) --------------
    "LLM_PROVIDER": {
        "name": "LLM_PROVIDER",
        "type": "str",
        "default": "byom",
        "description": "Provider name label; selects the provider JSON file (<name>.json).",
        "owner": "llm.providers.chat",
    },
    "LLM_PROTOCOL": {
        "name": "LLM_PROTOCOL",
        "type": "str",
        "default": "openai",
        "description": "Wire protocol: 'openai' (default) or 'anthropic'.",
        "owner": "llm.providers.chat",
    },
    "LLM_PROVIDER_CONFIG": {
        "name": "LLM_PROVIDER_CONFIG",
        "type": "str",
        "default": None,
        "description": "Explicit path to the provider JSON config file.",
        "owner": "llm.providers.chat",
    },
    "LLM_PROVIDER_CONFIG_DIR": {
        "name": "LLM_PROVIDER_CONFIG_DIR",
        "type": "str",
        "default": None,
        "description": "Directory searched for <provider>.json provider config files.",
        "owner": "llm.providers.chat",
    },
    "LLM_API_KEY": {
        "name": "LLM_API_KEY",
        "type": "str",
        "default": None,
        "description": "API key for the configured provider (highest-precedence key source).",
        "owner": "llm.providers.chat",
    },
    "LLM_BASE_URL": {
        "name": "LLM_BASE_URL",
        "type": "str",
        "default": None,
        "description": "Base URL for chat and embeddings when specific URLs are unset.",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_URL": {
        "name": "LLM_CHAT_URL",
        "type": "str",
        "default": None,
        "description": "Chat completions endpoint URL (takes precedence over LLM_BASE_URL).",
        "owner": "llm.providers.chat",
    },
    "LLM_EMBEDDINGS_URL": {
        "name": "LLM_EMBEDDINGS_URL",
        "type": "str",
        "default": None,
        "description": "Embeddings endpoint URL (takes precedence over LLM_BASE_URL).",
        "owner": "llm.providers.chat",
    },
    "LLM_EMBEDDING_URL": {
        "name": "LLM_EMBEDDING_URL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the embeddings endpoint URL.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_CHAT_MODEL": {
        "name": "LLM_HEAVY_CHAT_MODEL",
        "type": "str",
        "default": None,
        "description": "Model used for heavy (synthesis) chat calls.",
        "owner": "llm.providers.chat",
    },
    "HEAVY_CHAT_MODEL": {
        "name": "HEAVY_CHAT_MODEL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_CHAT_MODEL": {
        "name": "LLM_FAST_CHAT_MODEL",
        "type": "str",
        "default": None,
        "description": "Model used for fast (routing/classification) chat calls.",
        "owner": "llm.providers.chat",
    },
    "FAST_CHAT_MODEL": {
        "name": "FAST_CHAT_MODEL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_EMBEDDING_MODEL": {
        "name": "LLM_EMBEDDING_MODEL",
        "type": "str",
        "default": None,
        "description": "Model used for embedding vectors.",
        "owner": "llm.providers.chat",
    },
    "EMBEDDING_MODEL": {
        "name": "EMBEDDING_MODEL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the embedding model.",
        "owner": "llm.providers.chat",
    },
    "LLM_VISION_MODEL": {
        "name": "LLM_VISION_MODEL",
        "type": "str",
        "default": None,
        "description": "Model used for image-to-text vision calls.",
        "owner": "llm.providers.chat",
    },
    "VISION_MODEL": {
        "name": "VISION_MODEL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the vision model.",
        "owner": "llm.providers.chat",
    },
    "LLM_IMAGE_MODEL": {
        "name": "LLM_IMAGE_MODEL",
        "type": "str",
        "default": None,
        "description": "Model used for text-to-image generation.",
        "owner": "llm.providers.chat",
    },
    "IMAGE_MODEL": {
        "name": "IMAGE_MODEL",
        "type": "str",
        "default": None,
        "description": "Legacy alias for the image model.",
        "owner": "llm.providers.chat",
    },
    "LLM_IMAGE_MODEL_BASE_URL": {
        "name": "LLM_IMAGE_MODEL_BASE_URL",
        "type": "str",
        "default": "http://localhost:8188",
        "description": "Base URL for the image model (defaults to local ComfyUI).",
        "owner": "llm.providers.chat",
    },
    "LLM_IMAGE_WORKFLOW_PATH": {
        "name": "LLM_IMAGE_WORKFLOW_PATH",
        "type": "str",
        "default": None,
        "description": "Path to the ComfyUI workflow JSON used for thought images.",
        "owner": "llm.providers.chat",
    },
    "OPEN_ROUTER_API_KEY": {
        "name": "OPEN_ROUTER_API_KEY",
        "type": "str",
        "default": None,
        "description": "OpenRouter API key (fallback when LLM_API_KEY is unset for openrouter).",
        "owner": "llm.providers.chat",
    },
    "OPENROUTER_API_KEY": {
        "name": "OPENROUTER_API_KEY",
        "type": "str",
        "default": None,
        "description": "OpenRouter API key (fallback when LLM_API_KEY is unset for openrouter).",
        "owner": "llm.providers.chat",
    },
    "OPENROUTER_HTTP_REFERER": {
        "name": "OPENROUTER_HTTP_REFERER",
        "type": "str",
        "default": None,
        "description": "OpenRouter HTTP-Referer header value (optional).",
        "owner": "llm.providers.chat",
    },
    "OPENROUTER_APP_TITLE": {
        "name": "OPENROUTER_APP_TITLE",
        "type": "str",
        "default": "Inland Empire",
        "description": "OpenRouter X-Title header value (defaults to 'Inland Empire').",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_REASONING": {
        "name": "LLM_CHAT_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config applied to all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_REASONING": {
        "name": "LLM_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config fallback applied to all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_CHAT_REASONING": {
        "name": "LLM_FAST_CHAT_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_REASONING": {
        "name": "LLM_FAST_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config fallback for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_CHAT_REASONING": {
        "name": "LLM_HEAVY_CHAT_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_REASONING": {
        "name": "LLM_HEAVY_REASONING",
        "type": "json",
        "default": None,
        "description": "JSON reasoning config fallback for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_REASONING_EFFORT": {
        "name": "LLM_CHAT_REASONING_EFFORT",
        "type": "str",
        "default": None,
        "description": "Reasoning effort for all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_REASONING_MAX_TOKENS": {
        "name": "LLM_CHAT_REASONING_MAX_TOKENS",
        "type": "int",
        "default": None,
        "description": "Reasoning max tokens for all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_REASONING_EXCLUDE": {
        "name": "LLM_CHAT_REASONING_EXCLUDE",
        "type": "bool",
        "default": None,
        "description": "Exclude reasoning for all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_CHAT_REASONING_ENABLED": {
        "name": "LLM_CHAT_REASONING_ENABLED",
        "type": "bool",
        "default": None,
        "description": "Enable reasoning for all chat models.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_REASONING_EFFORT": {
        "name": "LLM_FAST_REASONING_EFFORT",
        "type": "str",
        "default": None,
        "description": "Reasoning effort for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_REASONING_MAX_TOKENS": {
        "name": "LLM_FAST_REASONING_MAX_TOKENS",
        "type": "int",
        "default": None,
        "description": "Reasoning max tokens for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_REASONING_EXCLUDE": {
        "name": "LLM_FAST_REASONING_EXCLUDE",
        "type": "bool",
        "default": None,
        "description": "Exclude reasoning for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_FAST_REASONING_ENABLED": {
        "name": "LLM_FAST_REASONING_ENABLED",
        "type": "bool",
        "default": None,
        "description": "Enable reasoning for the fast chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_REASONING_EFFORT": {
        "name": "LLM_HEAVY_REASONING_EFFORT",
        "type": "str",
        "default": None,
        "description": "Reasoning effort for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_REASONING_MAX_TOKENS": {
        "name": "LLM_HEAVY_REASONING_MAX_TOKENS",
        "type": "int",
        "default": None,
        "description": "Reasoning max tokens for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_REASONING_EXCLUDE": {
        "name": "LLM_HEAVY_REASONING_EXCLUDE",
        "type": "bool",
        "default": None,
        "description": "Exclude reasoning for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "LLM_HEAVY_REASONING_ENABLED": {
        "name": "LLM_HEAVY_REASONING_ENABLED",
        "type": "bool",
        "default": None,
        "description": "Enable reasoning for the heavy chat model.",
        "owner": "llm.providers.chat",
    },
    "DATABASE_BACKEND": {
        "name": "DATABASE_BACKEND",
        "type": "str",
        "default": "auto",
        "description": "Storage backend ('auto'/'sqlite' select SQLite + Chroma; 'postgres' raises).",
        "owner": "persistence.runtime_store",
    },
}
