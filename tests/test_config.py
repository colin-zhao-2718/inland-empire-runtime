import json

import pytest

from inland_empire import config
from inland_empire.llm.providers import chat as llm_provider

# Every public getter defined in config.py (kept in sync by hand).
GETTERS = [
    config.llm_http_timeout_seconds,
    config.llm_operation_timeout_seconds,
    config.planner_timeout_seconds,
    config.memory_maintenance_timeout_seconds,
    config.memory_maintenance_lease_seconds,
    config.memory_maintenance_max_attempts,
    config.memory_maintenance_retry_base_seconds,
    config.cognitive_pipeline_engine,
    config.web_search_provider,
    config.openrouter_web_engine,
    config.dynamic_lore_rag_enabled,
    config.dynamic_planning_enabled,
    config.dynamic_response_mode_enabled,
    config.dynamic_skill_routing_enabled,
    config.search_trusted_domains,
    config.log_dir,
    config.log_max_bytes,
    config.log_date,
    config.llm_trace_max_chars,
    config.trace_max_chars,
    config.persona_id,
    config.serve_port,
    config.gui_port,
]

CONFIG_OWNED_VARS = [
    "LLM_HTTP_TIMEOUT_SECONDS",
    "LLM_OPERATION_TIMEOUT_SECONDS",
    "PLANNER_TIMEOUT_SECONDS",
    "MEMORY_MAINTENANCE_TIMEOUT_SECONDS",
    "MEMORY_MAINTENANCE_LEASE_SECONDS",
    "MEMORY_MAINTENANCE_MAX_ATTEMPTS",
    "MEMORY_MAINTENANCE_RETRY_BASE_SECONDS",
    "COGNITIVE_PIPELINE_ENGINE",
    "WEB_SEARCH_PROVIDER",
    "OPENROUTER_WEB_ENGINE",
    "ENABLE_DYNAMIC_LORE_RAG",
    "LLM_DYNAMIC_PLANNING",
    "LLM_DYNAMIC_RESPONSE_MODE",
    "LLM_DYNAMIC_SKILL_ROUTING",
    "SEARCH_TRUSTED_DOMAINS",
    "IE_LOG_DIR",
    "IE_LOG_MAX_BYTES",
    "IE_LOG_DATE",
    "IE_LLM_TRACE_MAX_CHARS",
    "IE_TRACE_MAX_CHARS",
    "IE_PERSONA_ID",
    "IE_SERVE_PORT",
    "IE_GUI_PORT",
]


def _clear_config_vars(monkeypatch):
    for name in CONFIG_OWNED_VARS:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_defaults(monkeypatch):
    _clear_config_vars(monkeypatch)
    assert config.persona_id() == "cli-default"
    assert config.log_dir() == "data/logs"
    assert config.serve_port() == 8765
    assert config.gui_port() == 8766
    assert config.llm_http_timeout_seconds() == 20.0
    assert config.llm_operation_timeout_seconds() == 25.0
    assert config.planner_timeout_seconds() == 30.0
    assert config.memory_maintenance_timeout_seconds() == 30.0
    assert config.memory_maintenance_lease_seconds() == 60.0
    assert config.memory_maintenance_max_attempts() == 3
    assert config.memory_maintenance_retry_base_seconds() == 5.0
    assert config.cognitive_pipeline_engine() == "langgraph"
    assert config.web_search_provider() == "openrouter"
    assert config.openrouter_web_engine() == "exa"
    assert config.dynamic_lore_rag_enabled() is False
    assert config.dynamic_planning_enabled() is False
    assert config.dynamic_response_mode_enabled() is False
    assert config.dynamic_skill_routing_enabled() is False
    assert config.search_trusted_domains() == []
    assert config.log_max_bytes() == 25 * 1024 * 1024
    assert config.log_date() is None
    assert config.llm_trace_max_chars() == 0


def test_cognitive_pipeline_engine_is_validated(monkeypatch):
    monkeypatch.setenv("COGNITIVE_PIPELINE_ENGINE", "unknown")
    with pytest.raises(config.ConfigError, match="COGNITIVE_PIPELINE_ENGINE"):
        config.cognitive_pipeline_engine()
    assert config.trace_max_chars() == 1200


def test_dynamic_flags_are_truthy_set(monkeypatch):
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "yes")
    assert config.dynamic_planning_enabled() is True
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "0")
    assert config.dynamic_planning_enabled() is False
    # anything outside the truthy set silently disables (current behavior)
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "on")
    assert config.dynamic_planning_enabled() is False


def test_web_search_provider_is_stripped_and_lowered(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "  DuckDuckGo ")
    assert config.web_search_provider() == "duckduckgo"


def test_search_trusted_domains_splits_and_lowers(monkeypatch):
    monkeypatch.setenv("SEARCH_TRUSTED_DOMAINS", " Example.COM, gov.uk ,, ")
    assert config.search_trusted_domains() == ["example.com", "gov.uk"]


# ---------------------------------------------------------------------------
# Fail-loud coercion
# ---------------------------------------------------------------------------


def test_config_error_is_runtime_error():
    assert issubclass(config.ConfigError, RuntimeError)


def test_gui_port_invalid_raises_config_error(monkeypatch):
    monkeypatch.setenv("IE_GUI_PORT", "abc")
    with pytest.raises(config.ConfigError) as exc:
        config.gui_port()
    assert "IE_GUI_PORT" in str(exc.value)
    assert "abc" in str(exc.value)


def test_serve_port_invalid_raises_config_error(monkeypatch):
    monkeypatch.setenv("IE_SERVE_PORT", "abc")
    with pytest.raises(config.ConfigError):
        config.serve_port()


def test_llm_http_timeout_invalid_raises_config_error(monkeypatch):
    monkeypatch.setenv("LLM_HTTP_TIMEOUT_SECONDS", "abc")
    with pytest.raises(config.ConfigError) as exc:
        config.llm_http_timeout_seconds()
    assert "LLM_HTTP_TIMEOUT_SECONDS" in str(exc.value)
    assert "abc" in str(exc.value)


def test_planner_timeout_invalid_raises_config_error(monkeypatch):
    monkeypatch.setenv("PLANNER_TIMEOUT_SECONDS", "abc")
    with pytest.raises(config.ConfigError):
        config.planner_timeout_seconds()


# ---------------------------------------------------------------------------
# Deliberate fallbacks (current behavior preserved)
# ---------------------------------------------------------------------------


def test_log_max_bytes_falls_back_on_bad_value(monkeypatch):
    monkeypatch.setenv("IE_LOG_MAX_BYTES", "not-a-number")
    assert config.log_max_bytes() == 25 * 1024 * 1024


def test_trace_max_chars_falls_back_on_bad_value(monkeypatch):
    monkeypatch.setenv("IE_TRACE_MAX_CHARS", "garbage")
    assert config.trace_max_chars() == 1200


def test_llm_trace_max_chars_falls_back_on_bad_value(monkeypatch):
    monkeypatch.setenv("IE_LLM_TRACE_MAX_CHARS", "garbage")
    assert config.llm_trace_max_chars() == 1200


# ---------------------------------------------------------------------------
# validate_all
# ---------------------------------------------------------------------------


def test_validate_all_passes_with_defaults(monkeypatch):
    _clear_config_vars(monkeypatch)
    config.validate_all()


def test_validate_all_raises_on_first_invalid_value(monkeypatch):
    monkeypatch.setenv("IE_SERVE_PORT", "abc")
    with pytest.raises(config.ConfigError) as exc:
        config.validate_all()
    assert "IE_SERVE_PORT" in str(exc.value)


# ---------------------------------------------------------------------------
# ENV_CATALOG completeness
# ---------------------------------------------------------------------------


def test_catalog_covers_every_getter():
    getter_names = {g.__name__ for g in GETTERS}
    cataloged = {
        entry["getter"]
        for entry in config.ENV_CATALOG.values()
        if "getter" in entry
    }
    assert cataloged == getter_names


def test_catalog_entries_are_well_formed():
    for entry in config.ENV_CATALOG.values():
        assert entry["name"].strip()
        assert entry["type"].strip()
        assert entry["description"].strip()
        # exactly one of "getter" or "owner"
        has_getter = "getter" in entry
        has_owner = "owner" in entry
        assert has_getter != has_owner
        if has_getter:
            assert callable(getattr(config, entry["getter"], None))
        else:
            assert entry["owner"] in {
                "llm.providers.chat",
                "persistence.runtime_store",
            }


# ---------------------------------------------------------------------------
# Secrets by reference
# ---------------------------------------------------------------------------


def test_provider_json_api_key_env_reference(monkeypatch, tmp_path):
    config_path = tmp_path / "byom.json"
    config_path.write_text(
        json.dumps({"api_key_env": "IE_TEST_LLM_KEY"}), encoding="utf-8"
    )
    monkeypatch.setenv("LLM_PROVIDER_CONFIG", str(config_path))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("IE_TEST_LLM_KEY", "ref_secret_key")

    assert llm_provider.api_key() == "ref_secret_key"


def test_provider_json_api_key_env_missing_resolves_empty(monkeypatch, tmp_path):
    config_path = tmp_path / "byom.json"
    config_path.write_text(
        json.dumps({"api_key_env": "IE_TEST_MISSING_KEY"}), encoding="utf-8"
    )
    monkeypatch.setenv("LLM_PROVIDER_CONFIG", str(config_path))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("IE_TEST_MISSING_KEY", raising=False)
    monkeypatch.delenv("OPEN_ROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    # local endpoint → empty string, matching missing-key behavior
    monkeypatch.setenv("LLM_CHAT_URL", "http://localhost:11434/v1/chat/completions")

    assert llm_provider.api_key() == ""
