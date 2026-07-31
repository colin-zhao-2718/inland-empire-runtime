import json
import logging

from inland_empire.observability.logging_config import setup_logging
from inland_empire.observability.trace_logging import (
    TRACE_LLM_LOGGER,
    llm_trace_logger,
    log_trace,
)


def test_setup_logging_uses_dated_trace_filenames(tmp_path, monkeypatch):
    monkeypatch.setenv("IE_LOG_DATE", "2026-06-14")

    backend_log = setup_logging(str(tmp_path))

    assert backend_log.endswith("backend-2026-06-14.log")
    assert (tmp_path / "llm_calls-2026-06-14.log").exists()
    assert (tmp_path / "tool_calls-2026-06-14.log").exists()
    assert (tmp_path / "vector_search-2026-06-14.log").exists()


def test_llm_trace_logs_full_payload_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("IE_LOG_DATE", "2026-06-14")
    monkeypatch.delenv("IE_LLM_TRACE_MAX_CHARS", raising=False)
    setup_logging(str(tmp_path))

    long_text = "x" * 1600
    log_trace(llm_trace_logger, "chat_request", {"messages": [{"content": long_text}]})

    for handler in logging.getLogger(TRACE_LLM_LOGGER).handlers:
        handler.flush()

    line = (tmp_path / "llm_calls-2026-06-14.log").read_text(encoding="utf-8")
    payload = json.loads(line.split(" | ", 4)[-1])["payload"]
    assert payload["messages"][0]["content"] == long_text
