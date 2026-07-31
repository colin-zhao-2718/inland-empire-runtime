import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler

from inland_empire.observability.trace_logging import (
    TRACE_LLM_LOGGER,
    TRACE_TOOL_LOGGER,
    TRACE_VECTOR_LOGGER,
    get_request_id,
)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


def _dated_filename(filename: str, date_text: str) -> str:
    stem, ext = os.path.splitext(filename)
    return f"{stem}-{date_text}{ext or '.log'}"


def _log_max_bytes() -> int:
    try:
        return int(os.getenv("IE_LOG_MAX_BYTES", str(25 * 1024 * 1024)))
    except ValueError:
        return 25 * 1024 * 1024


def _build_handler(log_path: str) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        log_path,
        maxBytes=_log_max_bytes(),
        backupCount=5,
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | [req:%(request_id)s] | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.addFilter(RequestIdFilter())
    return handler


def setup_logging(log_dir: str, filename: str = "backend.log") -> str:
    os.makedirs(log_dir, exist_ok=True)
    date_text = os.getenv("IE_LOG_DATE") or datetime.now().strftime("%Y-%m-%d")
    log_path = os.path.join(log_dir, _dated_filename(filename, date_text))

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | [req:%(request_id)s] | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    stream_handler.addFilter(RequestIdFilter())

    file_handler = _build_handler(log_path)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)

    # Route uvicorn logs through root handlers.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lgr = logging.getLogger(name)
        lgr.handlers.clear()
        lgr.propagate = True
        lgr.setLevel(logging.INFO)

    trace_files = {
        TRACE_LLM_LOGGER: _dated_filename("llm_calls.log", date_text),
        TRACE_TOOL_LOGGER: _dated_filename("tool_calls.log", date_text),
        TRACE_VECTOR_LOGGER: _dated_filename("vector_search.log", date_text),
    }
    for logger_name, trace_filename in trace_files.items():
        trace_logger = logging.getLogger(logger_name)
        trace_logger.handlers.clear()
        trace_logger.propagate = False
        trace_logger.setLevel(logging.INFO)
        trace_logger.addHandler(_build_handler(os.path.join(log_dir, trace_filename)))

    return log_path
