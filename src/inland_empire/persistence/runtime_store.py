"""Runtime persistence boundary.

The Postgres backend was removed (decision 2026-08-14, see
docs/product_direction.md): the runtime is local-first. `DATABASE_BACKEND` is
accepted for compatibility — "auto" and "sqlite" both select the SQLite
facade (`persistence.sqlite_store`); "postgres" raises. Vector layer is always
Chroma.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType
from typing import Any

from inland_empire.settings import (
    SUPPORTED_BACKENDS,
    RuntimeStoreConfigurationError,
)

from . import sqlite_store

logger = logging.getLogger("InlandEmpire.RuntimeStore")


# Re-export for backward compatibility.
__all__ = [
    "RuntimeStoreConfigurationError",
    "SUPPORTED_BACKENDS",
    "active_backend",
    "configured_backend",
    "init_db",
    "runtime_backend_name",
    "vector_backend_name",
]


def configured_backend() -> str:
    raw = os.getenv("DATABASE_BACKEND", "auto").strip().lower() or "auto"
    if raw not in SUPPORTED_BACKENDS:
        if raw == "postgres":
            raise RuntimeStoreConfigurationError(
                "The Postgres backend was removed (local-first decision). "
                "Use SQLite: unset DATABASE_BACKEND or set it to 'sqlite'."
            )
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise RuntimeStoreConfigurationError(
            f"Unsupported DATABASE_BACKEND={raw!r}. Expected one of: {supported}."
        )
    return raw


def active_backend() -> str:
    # validate so DATABASE_BACKEND=postgres (removed) fails loudly here too,
    # consistent with get_store()
    configured_backend()
    return "sqlite"


def get_store() -> ModuleType:
    # validate the configured backend on every store access so misconfiguration
    # (e.g. the removed "postgres" value) fails loudly
    configured_backend()
    return sqlite_store


def runtime_backend_name() -> str:
    return "sqlite"


def vector_backend_name() -> str:
    return "chroma"


def __getattr__(name: str) -> Any:
    return getattr(get_store(), name)


def init_db() -> None:
    return get_store().init_db()
