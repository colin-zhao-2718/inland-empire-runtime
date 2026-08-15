from unittest.mock import Mock

import pytest

from inland_empire.llm import transport as llm_transport
from inland_empire.llm.providers import chat as llm_provider
from inland_empire.logic import generate_thought_images


def _set_models(monkeypatch, fast: str = "fast-model", heavy: str = "heavy-model") -> None:
    monkeypatch.setenv("LLM_FAST_CHAT_MODEL", fast)
    monkeypatch.setenv("LLM_HEAVY_CHAT_MODEL", heavy)


def _chat_response(content: str) -> Mock:
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    return response


def test_configured_client_routes_chat_to_configured_url(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_URL", "https://my-provider.test/v1/chat/completions")
    monkeypatch.setenv("LLM_API_KEY", "byom_test_key")
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    _set_models(monkeypatch, fast="fast-model")
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _chat_response("pong")

    monkeypatch.setattr("inland_empire.llm.transport.requests.post", fake_post)

    client = llm_transport.ConfiguredLLMClient()
    data = client.chat_once(
        model="fast-model",
        messages=[{"role": "user", "content": "ping"}],
        temperature=0,
        max_tokens=16,
    )

    assert captured["url"] == "https://my-provider.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer byom_test_key"
    assert captured["json"]["model"] == "fast-model"
    assert data["choices"][0]["message"]["content"] == "pong"


@pytest.mark.asyncio
async def test_async_fallback_rejects_reasoning_only_completion(monkeypatch):
    calls = []

    async def fake_call(*, model, **_kwargs):
        calls.append(model)
        if model == "reasoning-heavy":
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": None},
                    }
                ]
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"goal":"ok"}'},
                }
            ]
        }

    monkeypatch.setattr(
        llm_transport._client,
        "model_chain",
        lambda use_fast_first=False: ["reasoning-heavy", "structured-fast"],
    )
    monkeypatch.setattr(llm_transport, "_acall_chat_once", fake_call)

    result = await llm_transport._ainvoke_chat_with_fallback(
        messages=[{"role": "user", "content": "plan"}],
        temperature=0.2,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    assert calls == ["reasoning-heavy", "structured-fast"]
    assert result["choices"][0]["message"]["content"] == '{"goal":"ok"}'


def test_image_generation_uses_chat_modalities(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_URL", "https://img.test/v1/chat/completions")
    monkeypatch.setenv("LLM_API_KEY", "img_key")
    monkeypatch.delenv("LLM_IMAGE_WORKFLOW_PATH", raising=False)
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)
    captured = {}

    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [
            {
                "message": {
                    "images": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,ZmFrZQ=="},
                        }
                    ]
                }
            }
        ]
    }

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return response

    monkeypatch.setattr(
        "inland_empire.logic.generate_thought_images.requests.post", fake_post
    )

    data = generate_thought_images.generate_image_once(
        model="image-model",
        prompt="paint a thought",
        n=1,
        size="768x1024",
        response_format="b64_json",
    )

    assert captured["url"] == "https://img.test/v1/chat/completions"
    assert captured["json"]["modalities"] == ["image"]
    assert captured["json"]["model"] == "image-model"
    assert data["choices"][0]["message"]["images"]
