"""Pin the "model-visible ⟺ logged" invariant at the chat transport seam.

Anything that reaches a provider request must be reconstructable from the LLM
trace log (defensive-pattern convention). Here the seam is
`transport.chat_once`: the HTTP body sent to the provider is the ground truth
of "model-visible", and the `chat_request` trace record must carry exactly the
same messages.
"""

import json
import logging
from types import SimpleNamespace


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class _FakeResponse:
    status_code = 200

    def json(self):
        return {"choices": [{"message": {"content": "Pong"}}]}


def _chat_request_records(records: list[logging.LogRecord]) -> list[dict]:
    result = []
    for record in records:
        payload = json.loads(record.getMessage())
        if payload.get("event") == "chat_request":
            result.append(payload)
    return result


def test_chat_request_trace_matches_provider_http_body(monkeypatch):
    from inland_empire.llm import transport
    from inland_empire.observability.trace_logging import llm_trace_logger

    captured: list[dict] = []

    def fake_post(url, *, headers, json, timeout):
        captured.append({"url": url, "json": json})
        return _FakeResponse()

    monkeypatch.setattr(transport, "requests", SimpleNamespace(post=fake_post))

    handler = _Capture()
    handler.setLevel(logging.DEBUG)
    previous_level = llm_trace_logger.level
    llm_trace_logger.setLevel(logging.DEBUG)
    llm_trace_logger.addHandler(handler)
    try:
        answer = transport.generate_response(
            system_prompt="你是内心独白系统。",
            user_message="今天的雨让我想起里斯本的码头。",
            context=None,
            chat_history=[{"role": "user", "content": "你好"}],
        )
    finally:
        llm_trace_logger.removeHandler(handler)
        llm_trace_logger.setLevel(previous_level)

    assert answer == "Pong"
    assert len(captured) == 1

    request_records = _chat_request_records(handler.records)
    assert request_records, "no chat_request trace emitted"

    # The invariant: the messages the provider actually received are exactly
    # the messages the trace logged. If this fails, something reached the
    # model without being reconstructable from the session log.
    assert (
        request_records[0]["payload"]["messages"]
        == captured[0]["json"]["messages"]
    )
