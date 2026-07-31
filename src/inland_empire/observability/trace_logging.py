import json
import logging
import os
from contextvars import ContextVar, Token
from typing import Any

TRACE_LLM_LOGGER = "InlandEmpire.Trace.LLM"
TRACE_TOOL_LOGGER = "InlandEmpire.Trace.Tool"
TRACE_VECTOR_LOGGER = "InlandEmpire.Trace.Vector"
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

llm_trace_logger = logging.getLogger(TRACE_LLM_LOGGER)
tool_trace_logger = logging.getLogger(TRACE_TOOL_LOGGER)
vector_trace_logger = logging.getLogger(TRACE_VECTOR_LOGGER)


def get_request_id() -> str:
    return request_id_var.get()


def set_request_id(request_id: str) -> Token:
    return request_id_var.set(request_id)


def reset_request_id(token: Token) -> None:
    request_id_var.reset(token)


def _trace_max_len(logger: logging.Logger | None = None) -> int:
    if logger and logger.name == TRACE_LLM_LOGGER:
        raw = os.getenv("IE_LLM_TRACE_MAX_CHARS", "0")
    else:
        raw = os.getenv("IE_TRACE_MAX_CHARS", "1200")
    try:
        return int(raw)
    except ValueError:
        return 1200


def truncate_text(value: Any, max_len: int = 1200) -> Any:
    if max_len <= 0:
        return value
    if isinstance(value, str):
        if len(value) <= max_len:
            return value
        return f"{value[:max_len]}... [truncated {len(value) - max_len} chars]"
    if isinstance(value, list):
        return [truncate_text(item, max_len=max_len) for item in value[:20]]
    if isinstance(value, dict):
        return {
            str(key): truncate_text(val, max_len=max_len)
            for key, val in list(value.items())[:40]
        }
    return value


def log_trace(logger: logging.Logger, event: str, payload: dict[str, Any]) -> None:
    try:
        safe_payload = truncate_text(payload, max_len=_trace_max_len(logger))
        logger.info(
            json.dumps(
                {
                    "event": event,
                    "request_id": get_request_id(),
                    "payload": safe_payload,
                },
                ensure_ascii=False,
                default=str,
            )
        )
    except Exception as exc:
        logger.error(
            json.dumps(
                {
                    "event": "trace_logging_failed",
                    "payload": {"original_event": event, "error": str(exc)},
                },
                ensure_ascii=False,
            )
        )
