import json
from unittest.mock import Mock

from inland_empire.llm.local_embedding import ConfiguredEmbeddingFunction
from inland_empire.llm.providers import chat as llm_provider


def _set_provider_config(monkeypatch, tmp_path, provider: str, payload: dict) -> None:
    config_path = tmp_path / f"{provider}.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER_CONFIG", str(config_path))


def _set_models(monkeypatch, fast: str = "fast-model", heavy: str = "heavy-model") -> None:
    monkeypatch.setenv("LLM_FAST_CHAT_MODEL", fast)
    monkeypatch.setenv("LLM_HEAVY_CHAT_MODEL", heavy)


def test_openrouter_headers_accept_project_env_name(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.delenv("LLM_PROVIDER_CONFIG", raising=False)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPEN_ROUTER_API_KEY", "or_test_key")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "Inland Empire Test")
    monkeypatch.setenv("OPENROUTER_HTTP_REFERER", "https://example.test")

    headers = llm_provider.auth_headers()

    assert headers["Authorization"] == "Bearer or_test_key"
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Title"] == "Inland Empire Test"
    assert headers["HTTP-Referer"] == "https://example.test"


def test_llm_api_key_env_used_for_byom(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER_CONFIG", raising=False)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    monkeypatch.setenv("LLM_API_KEY", "byom_test_key")
    assert llm_provider.api_key() == "byom_test_key"


def test_model_chain_uses_configured_models(monkeypatch):
    _set_models(monkeypatch, fast="fast-model", heavy="heavy-model")
    monkeypatch.delenv("LLM_PROVIDER_CONFIG", raising=False)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)

    assert llm_provider.model_chain(use_fast_first=True) == [
        "fast-model",
        "heavy-model",
    ]
    assert llm_provider.model_chain(use_fast_first=False) == [
        "heavy-model",
        "fast-model",
    ]


def test_base_url_joins_chat_and_embedding_endpoints(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://my-provider.test/v1")
    monkeypatch.setenv("LLM_EMBEDDING_MODEL", "embed-model")
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)

    assert (
        llm_provider.chat_url()
        == "https://my-provider.test/v1/chat/completions"
    )
    assert llm_provider.embeddings_url() == "https://my-provider.test/v1/embeddings"


def test_provider_json_can_supply_key_and_models(monkeypatch, tmp_path):
    _set_provider_config(
        monkeypatch,
        tmp_path,
        "byom",
        {
            "api_key": "json_key",
            "fast_chat_model": "custom-fast",
            "heavy_chat_model": "custom-heavy",
            "embedding_model": "custom-embed",
            "image_model": "custom-image",
            "fast_chat_reasoning": {"effort": "none", "exclude": True},
            "heavy_chat_reasoning": {"max_tokens": 512, "exclude": True},
        },
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_FAST_CHAT_MODEL", raising=False)
    monkeypatch.delenv("LLM_HEAVY_CHAT_MODEL", raising=False)
    monkeypatch.delenv("LLM_EMBEDDING_MODEL", raising=False)

    assert llm_provider.auth_headers()["Authorization"] == "Bearer json_key"
    assert llm_provider.model_chain(use_fast_first=True) == [
        "custom-fast",
        "custom-heavy",
    ]
    assert llm_provider.embedding_model() == "custom-embed"
    assert llm_provider.image_model() == "custom-image"
    assert llm_provider.reasoning_for_model("custom-fast") == {
        "effort": "none",
        "exclude": True,
    }
    assert llm_provider.reasoning_for_model("custom-heavy") == {
        "max_tokens": 512,
        "exclude": True,
    }


def test_reasoning_env_override_for_fast_model(monkeypatch):
    _set_models(monkeypatch)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    monkeypatch.setenv("LLM_FAST_REASONING_EFFORT", "minimal")
    monkeypatch.setenv("LLM_FAST_REASONING_EXCLUDE", "false")

    assert llm_provider.reasoning_for_model(llm_provider.fast_chat_model()) == {
        "effort": "minimal",
        "exclude": False,
    }


def test_generic_reasoning_env_applies_to_configured_models(monkeypatch):
    _set_models(monkeypatch)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    monkeypatch.setenv("LLM_REASONING", '{"effort":"none","exclude":true}')

    assert llm_provider.reasoning_for_model(llm_provider.fast_chat_model()) == {
        "effort": "none",
        "exclude": True,
    }
    assert llm_provider.reasoning_for_model(llm_provider.heavy_chat_model()) == {
        "effort": "none",
        "exclude": True,
    }


def test_embedding_request_uses_configured_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_EMBEDDINGS_URL", "https://embed.test/v1/embeddings")
    monkeypatch.setenv("LLM_EMBEDDING_MODEL", "embed-model")
    monkeypatch.setenv("LLM_API_KEY", "embed_key")
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    captured = {}

    response = Mock()
    response.status_code = 200
    response.json.return_value = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}

    def fake_post(url, *, json, headers, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return response

    monkeypatch.setattr("inland_empire.llm.local_embedding.requests.post", fake_post)

    embed_fn = ConfiguredEmbeddingFunction(model_name="embed-model")
    result = embed_fn.embed_query("你好")

    assert captured["url"] == "https://embed.test/v1/embeddings"
    assert captured["json"] == {"model": "embed-model", "input": ["你好"]}
    assert captured["headers"]["Authorization"] == "Bearer embed_key"
    assert result == [0.1, 0.2, 0.3]


def test_embedding_bare_array_shape_accepted(monkeypatch):
    monkeypatch.setenv("LLM_EMBEDDINGS_URL", "http://localhost:11434/v1/embeddings")
    monkeypatch.setenv("LLM_EMBEDDING_MODEL", "local-embed")
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)

    response = Mock()
    response.status_code = 200
    response.json.return_value = {"embeddings": [[0.1, 0.2]]}

    def fake_post(url, *, json, headers, timeout):
        return response

    monkeypatch.setattr("inland_empire.llm.local_embedding.requests.post", fake_post)

    embed_fn = ConfiguredEmbeddingFunction(model_name="local-embed")
    result = embed_fn.embed_query("hi")

    assert result == [0.1, 0.2]
