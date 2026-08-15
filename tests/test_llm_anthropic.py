import json

from inland_empire.llm.providers import anthropic
from inland_empire.llm.providers import chat as llm_provider


def test_anthropic_payload_build():
    payload, reasoning = anthropic.build_anthropic_payload(
        model="claude-sonnet",
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello"},
        ],
        temperature=0.2,
        max_tokens=128,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Search",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )

    assert reasoning is None
    assert payload["model"] == "claude-sonnet"
    assert payload["max_tokens"] == 128
    assert payload["temperature"] == 0.2
    assert payload["system"] == "Be brief."
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
    assert payload["tools"][0]["name"] == "search_web"
    assert payload["tools"][0]["input_schema"] == {
        "type": "object",
        "properties": {},
    }
    assert payload["tool_choice"] == {"type": "auto"}


def test_anthropic_headers(monkeypatch):
    monkeypatch.setenv("LLM_PROTOCOL", "anthropic")
    monkeypatch.setenv("LLM_API_KEY", "anthropic_key")
    monkeypatch.setattr(llm_provider, "_provider_config_path", lambda: None)

    headers = llm_provider.auth_headers()

    assert headers["x-api-key"] == "anthropic_key"
    assert headers["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in headers


def test_anthropic_response_normalization():
    data = anthropic.normalize_anthropic_response(
        {
            "id": "msg_1",
            "model": "claude-sonnet",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "world"},
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "search_web",
                    "input": {"q": "x"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 2},
        }
    )

    message = data["choices"][0]["message"]
    assert message["content"] == "hello world"
    assert message["tool_calls"][0]["function"]["name"] == "search_web"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    assert data["choices"][0]["finish_reason"] == "tool_calls"


def test_anthropic_tool_schema_converts_function_tool():
    schema = anthropic.anthropic_tool_schema(
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    )
    assert schema == {
        "name": "search",
        "description": "Search",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }


def test_anthropic_tool_schema_missing_function():
    assert anthropic.anthropic_tool_schema({"type": "function"}) == {
        "name": "unknown",
        "description": "",
        "input_schema": {},
    }


def test_anthropic_content_string_and_none():
    assert anthropic.anthropic_content("hi") == "hi"
    assert anthropic.anthropic_content(None) == ""


def test_anthropic_content_text_and_image_blocks():
    blocks = anthropic.anthropic_content(
        [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
        ]
    )
    assert blocks == [
        {"type": "text", "text": "hello"},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/img.png"}},
    ]


def test_anthropic_image_source_data_url():
    source = anthropic.anthropic_image_source("data:image/png;base64,ZmFrZQ==")
    assert source["type"] == "base64"
    assert source["media_type"] == "image/png"
    assert source["data"] == "66616b65"


def test_anthropic_image_source_http_url():
    assert anthropic.anthropic_image_source("https://x.test/a.png") == {
        "type": "url",
        "url": "https://x.test/a.png",
    }


def test_anthropic_image_source_invalid():
    assert anthropic.anthropic_image_source("not a url") is None
    assert anthropic.anthropic_image_source("") is None


def test_anthropic_response_normalization_max_tokens_length():
    data = anthropic.normalize_anthropic_response(
        {
            "id": "msg_1",
            "model": "claude",
            "content": [],
            "stop_reason": "max_tokens",
            "usage": {},
        }
    )
    assert data["choices"][0]["finish_reason"] == "length"
    assert data["choices"][0]["message"]["content"] is None
