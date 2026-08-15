import pytest
from pydantic import BaseModel

from inland_empire.llm import structured, transport


@pytest.mark.asyncio
async def test_structured_generation_retries_invalid_nonempty_json(monkeypatch):
    calls = []

    async def fake_call(*, model, **_kwargs):
        calls.append(model)
        content = '{"goal":' if len(calls) == 1 else '{"goal":"ok"}'
        return {"choices": [{"message": {"content": content}}]}

    class Goal(BaseModel):
        goal: str

    monkeypatch.setattr(
        transport._client, "model_chain", lambda use_fast_first=False: ["schema-model"]
    )
    monkeypatch.setattr(transport, "_acall_chat_once", fake_call)

    result = await structured.agenerate_structured("system", "user", Goal)

    assert result == {"goal": "ok"}
    assert calls == ["schema-model", "schema-model"]


def test_parse_json_lenient_code_fenced():
    assert structured._parse_json_lenient('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_lenient_nested_braces():
    assert structured._parse_json_lenient(
        '{"outer": {"inner": [1, 2, {"deep": true}]}}'
    ) == {"outer": {"inner": [1, 2, {"deep": True}]}}


def test_parse_json_lenient_leading_prose_returns_none():
    assert structured._parse_json_lenient('here is the answer: {"a": 1}') is None


def test_parse_json_lenient_trailing_prose_returns_none():
    assert structured._parse_json_lenient('{"a": 1} and that is final') is None


def test_parse_json_lenient_invalid_json_returns_none():
    assert structured._parse_json_lenient("not json at all") is None
