"""Bring-your-own-model LLM provider configuration.

The runtime is provider-agnostic: you bring your own API key, base URL, and
model names. Two wire protocols are supported:

- ``openai`` (default): OpenAI Chat Completions, and compatible services such
  as OpenRouter, Together, Groq, vLLM, or a local Ollama OpenAI-compatible
  endpoint (``http://localhost:11434/v1``).
- ``anthropic``: Anthropic Messages API and compatible proxies.

Configuration precedence: environment variables first, then an optional JSON
config file (``llm_providers/byom.json``, or ``LLM_PROVIDER_CONFIG``).

The API key can be supplied inline in the JSON (``api_key``) or by reference
(``api_key_env`` — the name of an env var holding the key). Prefer the
``api_key_env`` reference form so secrets never live in tracked JSON.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

from inland_empire.config import (
    search_trusted_domains as _config_search_trusted_domains,
)
from inland_empire.settings import ENV_PATH, PROJECT_ROOT

load_dotenv(dotenv_path=ENV_PATH)

PROTOCOL_OPENAI = "openai"
PROTOCOL_ANTHROPIC = "anthropic"
SUPPORTED_PROTOCOLS = (PROTOCOL_OPENAI, PROTOCOL_ANTHROPIC)

DEFAULT_ENDPOINTS: dict[str, dict[str, str]] = {
    PROTOCOL_OPENAI: {
        "chat": "https://api.openai.com/v1/chat/completions",
        "embeddings": "https://api.openai.com/v1/embeddings",
    },
    PROTOCOL_ANTHROPIC: {
        "chat": "https://api.anthropic.com/v1/messages",
        "embeddings": "",
    },
}

# Legacy provider names are accepted but treated as plain BYOM configurations;
# the protocol and endpoints always come from the user's own config.
PROVIDER_ALIASES = {
    "open-router": "openrouter",
    "open_router": "openrouter",
}


@dataclass(frozen=True)
class ChatProviderDefaults:
    label: str
    url: str
    embeddings_url: str
    api_key_env: tuple[str, ...]
    fast_model: str
    heavy_model: str
    embedding_model: str
    vision_model: str
    image_model: str
    fast_chat_reasoning: dict[str, Any] | None = None
    heavy_chat_reasoning: dict[str, Any] | None = None
    chat_reasoning: dict[str, Any] | None = None


def _env_first(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def provider_name() -> str:
    """Return the configured provider name (informational label)."""
    raw = os.getenv("LLM_PROVIDER", "byom").strip().lower()
    return PROVIDER_ALIASES.get(raw, raw)


def provider_protocol() -> str:
    """Return the wire protocol: ``openai`` (default) or ``anthropic``."""
    raw = os.getenv("LLM_PROTOCOL", "").strip().lower()
    if not raw:
        raw = _config_first("protocol")
    if not raw:
        return PROTOCOL_OPENAI
    if raw in SUPPORTED_PROTOCOLS:
        return raw
    raise ValueError(
        f"Unsupported LLM_PROTOCOL={raw!r}. Supported: {', '.join(SUPPORTED_PROTOCOLS)}"
    )


def _provider_config_path() -> Path | None:
    explicit = _env_first("LLM_PROVIDER_CONFIG")
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.exists() else None

    provider = provider_name()
    config_dir = _env_first("LLM_PROVIDER_CONFIG_DIR")
    candidates: list[Path] = []
    if config_dir:
        candidates.append(Path(config_dir).expanduser() / f"{provider}.json")
    candidates.extend(
        [
            ENV_PATH.parent / "llm_providers" / f"{provider}.json",
            ENV_PATH.parent / f"{provider}.json",
            Path(__file__).with_name(f"{provider}.json"),
        ]
    )
    return next((path for path in candidates if path.exists()), None)


def provider_config() -> dict[str, Any]:
    path = _provider_config_path()
    if not path:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to read LLM provider config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"LLM provider config {path} must be a JSON object")
    return data


def _config_first(*names: str) -> str:
    config = provider_config()
    for name in names:
        value = config.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _config_value(*names: str) -> Any:
    config = provider_config()
    for name in names:
        value = config.get(name)
        if value is not None:
            return value
    return None


def _env_json(name: str) -> Any:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON when set") from exc


def _env_bool(name: str) -> bool | None:
    # Deliberately NOT inland_empire.config._env_bool: that helper takes a
    # default and raises ConfigError, whereas provider reasoning flags need
    # tri-state (None when unset) and ValueError on bad input.
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _coerce_bool(value: Any, field_name: str) -> bool:
    # Operates on provider-JSON values (not env), so it stays local; the env
    # bool coercion lives in inland_empire.config._env_bool.
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"1", "true", "yes", "y", "on"}:
            return True
        if raw in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"LLM reasoning {field_name} must be a boolean")


def _coerce_provider_bool(value: Any, field_name: str) -> bool:
    # Same reasoning as _coerce_bool: JSON-value coercion, not env coercion.
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"1", "true", "yes", "y", "on"}:
            return True
        if raw in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"LLM provider {field_name} must be a boolean")


def _env_int(name: str) -> int | None:
    # Deliberately NOT inland_empire.config._env_int: that helper takes a
    # default and raises ConfigError; provider reasoning max_tokens needs
    # tri-state (None when unset) and ValueError on bad input.
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _reasoning_from_env(prefix: str) -> dict[str, Any] | None:
    if prefix == "CHAT":
        direct = _env_json("LLM_CHAT_REASONING")
        if direct is None:
            direct = _env_json("LLM_REASONING")
    else:
        direct = _env_json(f"LLM_{prefix}_CHAT_REASONING")
        if direct is None:
            direct = _env_json(f"LLM_{prefix}_REASONING")
    if direct is not None:
        return _normalize_reasoning_config(direct)

    config: dict[str, Any] = {}
    effort = _env_first(f"LLM_{prefix}_REASONING_EFFORT")
    if effort:
        config["effort"] = effort
    max_tokens = _env_int(f"LLM_{prefix}_REASONING_MAX_TOKENS")
    if max_tokens is not None:
        config["max_tokens"] = max_tokens
    exclude = _env_bool(f"LLM_{prefix}_REASONING_EXCLUDE")
    if exclude is not None:
        config["exclude"] = exclude
    enabled = _env_bool(f"LLM_{prefix}_REASONING_ENABLED")
    if enabled is not None:
        config["enabled"] = enabled
    return _normalize_reasoning_config(config) if config else None


def _normalize_reasoning_config(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if value is False:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return {"effort": stripped}
    if not isinstance(value, dict):
        raise ValueError("LLM reasoning config must be a JSON object")

    allowed = {"effort", "max_tokens", "exclude", "enabled"}
    config = {key: value[key] for key in allowed if key in value}
    if not config:
        return None
    if "effort" in config and str(config["effort"]).strip():
        config["effort"] = str(config["effort"]).strip()
    if "max_tokens" in config:
        config["max_tokens"] = int(config["max_tokens"])
    if "exclude" in config:
        config["exclude"] = _coerce_bool(config["exclude"], "exclude")
    if "enabled" in config:
        config["enabled"] = _coerce_bool(config["enabled"], "enabled")
    if "effort" in config and "max_tokens" in config:
        raise ValueError("LLM reasoning config cannot set both effort and max_tokens")
    return config


def _provider_defaults() -> ChatProviderDefaults:
    protocol = provider_protocol()
    default_url = DEFAULT_ENDPOINTS[protocol]["chat"]
    default_embeddings = DEFAULT_ENDPOINTS[protocol]["embeddings"]
    return ChatProviderDefaults(
        label=f"BYOM ({protocol})",
        url=default_url,
        embeddings_url=default_embeddings,
        api_key_env=("LLM_API_KEY",),
        fast_model="",
        heavy_model="",
        embedding_model="",
        vision_model="",
        image_model="",
        fast_chat_reasoning=None,
        heavy_chat_reasoning=None,
        chat_reasoning=None,
    )


def provider_label() -> str:
    return _provider_defaults().label


def _normalize_base_url(raw: str) -> str:
    candidate = (raw or "").strip()
    if not candidate:
        return ""

    split = urlsplit(candidate)
    if split.scheme and split.netloc:
        path = split.path.rstrip("/")
        if path in {"", "/api", "/api/chat", "/api/embed"}:
            return urlunsplit((split.scheme, split.netloc, "", "", ""))
        return urlunsplit((split.scheme, split.netloc, path, "", ""))
    return candidate.rstrip("/")


def _join_endpoint(base: str, protocol: str, kind: str) -> str:
    """Join a configured base URL onto the protocol's endpoint path."""
    normalized = _normalize_base_url(base)
    if protocol == PROTOCOL_ANTHROPIC:
        if kind == "chat":
            if normalized.endswith("/messages"):
                return normalized
            return f"{normalized}/v1/messages"
        return normalized
    if kind == "chat":
        if normalized.endswith("/chat/completions"):
            return normalized
        if normalized.endswith("/v1"):
            return f"{normalized}/chat/completions"
        return f"{normalized}/v1/chat/completions"
    if normalized.endswith("/embeddings"):
        return normalized
    if normalized.endswith("/v1"):
        return f"{normalized}/embeddings"
    return f"{normalized}/v1/embeddings"


def chat_url() -> str:
    configured = (
        _env_first("LLM_CHAT_URL", "LLM_BASE_URL")
        or _config_first("chat_url", "base_url")
    )
    if configured:
        return _join_endpoint(configured, provider_protocol(), "chat")
    return _provider_defaults().url


def embeddings_url() -> str:
    url = _env_first("LLM_EMBEDDINGS_URL", "LLM_EMBEDDING_URL") or _config_first(
        "embeddings_url", "embedding_url"
    )
    if url:
        return _join_endpoint(url, provider_protocol(), "embeddings")
    base = _env_first("LLM_BASE_URL") or _config_first("base_url")
    if base:
        return _join_endpoint(base, provider_protocol(), "embeddings")
    default = _provider_defaults().embeddings_url
    if not default:
        raise ValueError(
            "This protocol has no default embeddings endpoint. "
            "Set LLM_EMBEDDINGS_URL (OpenAI-compatible embeddings API)."
        )
    return default


def api_key() -> str:
    """Resolve the provider API key.

    Precedence: ``LLM_API_KEY`` env, then inline ``api_key``/``key`` in the
    provider JSON, then a secrets-by-reference ``api_key_env`` JSON key (the
    name of an env var holding the key; an unset referenced var resolves to an
    empty string, matching the missing-key behavior), then OpenRouter's key
    env vars, then an empty string for local endpoints.
    """
    key = _env_first("LLM_API_KEY")
    if not key:
        key = _config_first("api_key", "key")
    if not key:
        key = _api_key_from_env_reference()
    if not key and provider_name() == "openrouter":
        key = _env_first("OPEN_ROUTER_API_KEY", "OPENROUTER_API_KEY")
    if not key:
        if _is_local_url(chat_url()):
            return ""
        try:
            if _is_local_url(embeddings_url()):
                return ""
        except ValueError:
            pass
        raise ValueError(
            "Missing LLM API key. Set LLM_API_KEY (or api_key / api_key_env "
            "in the provider JSON)."
        )
    return key


def _api_key_from_env_reference() -> str:
    env_name = _config_first("api_key_env")
    if not env_name:
        return ""
    return _env_first(env_name)


def _is_local_url(url: str) -> bool:
    return any(
        host in (url or "").lower()
        for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
    )


def auth_headers() -> dict[str, str]:
    base = {"Content-Type": "application/json"}
    if provider_protocol() == PROTOCOL_ANTHROPIC:
        base.update(
            {
                "x-api-key": api_key(),
                "anthropic-version": "2023-06-01",
            }
        )
        return base

    key = api_key()
    if key:
        base["Authorization"] = f"Bearer {key}"
    provider = provider_name()
    if provider == "openrouter":
        referer = _env_first("OPENROUTER_HTTP_REFERER") or _config_first(
            "http_referer", "referer"
        )
        title = (
            _env_first("OPENROUTER_APP_TITLE")
            or _config_first("app_title", "title")
            or "Inland Empire"
        )
        if referer:
            base["HTTP-Referer"] = referer
        if title:
            base["X-Title"] = title
    return base


def heavy_chat_model() -> str:
    model = _env_first("LLM_HEAVY_CHAT_MODEL", "HEAVY_CHAT_MODEL")
    if not model:
        model = _config_first("heavy_chat_model")
    if not model:
        raise ValueError(
            "Missing heavy chat model. Set LLM_HEAVY_CHAT_MODEL "
            "(or heavy_chat_model in the provider JSON)."
        )
    return model


def fast_chat_model() -> str:
    model = _env_first("LLM_FAST_CHAT_MODEL", "FAST_CHAT_MODEL")
    if not model:
        model = _config_first("fast_chat_model")
    if not model:
        raise ValueError(
            "Missing fast chat model. Set LLM_FAST_CHAT_MODEL "
            "(or fast_chat_model in the provider JSON)."
        )
    return model


def model_chain(use_fast_first: bool = False) -> list[str]:
    heavy = heavy_chat_model()
    fast = fast_chat_model()
    if use_fast_first:
        return [fast, heavy] if fast != heavy else [fast]
    return [heavy, fast] if heavy != fast else [heavy]


def _generic_chat_reasoning() -> dict[str, Any] | None:
    config = _reasoning_from_env("CHAT")
    if config is None:
        config = _normalize_reasoning_config(
            _config_value("chat_reasoning", "reasoning")
        )
    return config


def reasoning_for_model(model: str) -> dict[str, Any] | None:
    if model == fast_chat_model():
        config = _reasoning_from_env("FAST")
        if config is None:
            config = _normalize_reasoning_config(
                _config_value("fast_chat_reasoning", "fast_reasoning")
            )
        if config is None:
            config = _generic_chat_reasoning()
        return dict(config) if config else None

    if model == heavy_chat_model():
        config = _reasoning_from_env("HEAVY")
        if config is None:
            config = _normalize_reasoning_config(
                _config_value("heavy_chat_reasoning", "heavy_reasoning")
            )
        if config is None:
            config = _generic_chat_reasoning()
        return dict(config) if config else None

    config = _generic_chat_reasoning()
    return dict(config) if config else None


def embedding_model() -> str:
    model = _env_first("LLM_EMBEDDING_MODEL", "EMBEDDING_MODEL")
    if not model:
        model = _config_first("embedding_model")
    if not model:
        raise ValueError(
            "Missing embedding model. Set LLM_EMBEDDING_MODEL "
            "(or embedding_model in the provider JSON)."
        )
    return model


def vision_model() -> str:
    model = _env_first("LLM_VISION_MODEL", "VISION_MODEL")
    if not model:
        model = _config_first("vision_model")
    if not model:
        raise ValueError(
            "Missing vision model. Set LLM_VISION_MODEL "
            "(or vision_model in the provider JSON)."
        )
    return model


def image_model() -> str:
    model = _env_first("LLM_IMAGE_MODEL", "IMAGE_MODEL")
    if not model:
        model = _config_first("image_model")
    if not model:
        raise ValueError(
            "Missing image model. Set LLM_IMAGE_MODEL "
            "(or image_model in the provider JSON)."
        )
    return model


def image_model_base_url() -> str:
    configured = _env_first("LLM_IMAGE_MODEL_BASE_URL") or _config_first(
        "image_model_base_url"
    )
    if configured:
        return _normalize_base_url(configured)
    # Default to the local ComfyUI workflow endpoint for thought images.
    return "http://localhost:8188"


def workflow_path() -> Path | None:
    configured = _env_first("LLM_IMAGE_WORKFLOW_PATH") or _config_first(
        "workflow_path"
    )
    if not configured:
        return None
    path = Path(str(configured)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def search_trusted_domains() -> list[str]:
    # Single home for this env var is inland_empire.config; keep this public
    # alias so chat.py's call surface stays unchanged.
    return _config_search_trusted_domains()
