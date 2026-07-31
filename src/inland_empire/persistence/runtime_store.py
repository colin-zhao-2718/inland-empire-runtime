"""Runtime persistence boundary.

Default behavior is ``DATABASE_BACKEND=auto``: prefer Postgres when configured
and reachable, otherwise fall back to local SQLite. Explicit ``postgres`` keeps
failing fast when the hosted store is unavailable.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType
from typing import Any

from inland_empire.settings import (
    POSTGRES_URL,  # noqa: F401 - compatibility seam used by existing callers/tests
    SUPPORTED_BACKENDS,
    RuntimeStoreConfigurationError,
    postgres_url,
)

from . import sqlite_store

logger = logging.getLogger("InlandEmpire.RuntimeStore")
_ACTIVE_BACKEND: str | None = None
_POSTGRES_UNAVAILABLE_REASON = ""


# Re-export for backward compatibility.
__all__ = [
    "POSTGRES_URL",
    "RuntimeStoreConfigurationError",
    "SUPPORTED_BACKENDS",
    "active_backend",
    "configured_backend",
    "init_db",
    "postgres_unavailable_reason",
    "postgres_url",
    "reset_backend_cache",
    "runtime_backend_name",
    "selected_backend",
    "vector_backend_name",
]


def configured_backend() -> str:
    raw = os.getenv("DATABASE_BACKEND", "auto").strip().lower() or "auto"
    if raw not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise RuntimeStoreConfigurationError(
            f"Unsupported DATABASE_BACKEND={raw!r}. Expected one of: {supported}."
        )
    return raw


def selected_backend() -> str:
    return active_backend()


def reset_backend_cache() -> None:
    global _ACTIVE_BACKEND, _POSTGRES_UNAVAILABLE_REASON
    _ACTIVE_BACKEND = None
    _POSTGRES_UNAVAILABLE_REASON = ""


def postgres_unavailable_reason() -> str:
    return _POSTGRES_UNAVAILABLE_REASON


def _postgres_healthcheck() -> tuple[bool, str]:
    if not postgres_url():
        return False, "missing_postgres_url"
    try:
        from .postgres.connection import get_db

        with get_db() as conn:
            conn.execute("SELECT 1")
        return True, ""
    except Exception as exc:
        return False, str(exc)


def active_backend() -> str:
    global _ACTIVE_BACKEND, _POSTGRES_UNAVAILABLE_REASON
    if _ACTIVE_BACKEND:
        return _ACTIVE_BACKEND

    configured = configured_backend()
    if configured == "sqlite":
        _ACTIVE_BACKEND = "sqlite"
        return _ACTIVE_BACKEND

    ok, reason = _postgres_healthcheck()
    if ok:
        _POSTGRES_UNAVAILABLE_REASON = ""
        _ACTIVE_BACKEND = "postgres"
        return _ACTIVE_BACKEND

    _POSTGRES_UNAVAILABLE_REASON = reason
    if configured == "postgres":
        raise RuntimeStoreConfigurationError(
            "DATABASE_BACKEND=postgres is selected but Postgres is unavailable: "
            f"{reason}"
        )

    logger.warning("Postgres unavailable; falling back to SQLite: %s", reason)
    _ACTIVE_BACKEND = "sqlite"
    return _ACTIVE_BACKEND


def get_store() -> ModuleType:
    backend = active_backend()
    if backend == "sqlite":
        return sqlite_store
    from .postgres import runtime_store as postgres_store

    return postgres_store


def runtime_backend_name() -> str:
    return active_backend()


def vector_backend_name() -> str:
    return "pgvector" if active_backend() == "postgres" else "chroma"


def __getattr__(name: str) -> Any:
    return getattr(get_store(), name)


def init_db() -> None:
    return get_store().init_db()
