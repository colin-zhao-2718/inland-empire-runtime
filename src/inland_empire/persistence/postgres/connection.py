from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from inland_empire.settings import POSTGRES_CONNECT_TIMEOUT_SECONDS


def _load_psycopg() -> Any:
    from inland_empire.settings import RuntimeStoreConfigurationError

    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeStoreConfigurationError(
            "DATABASE_BACKEND=postgres requires the 'psycopg[binary]' dependency. "
            "Install backend dependencies before selecting Postgres."
        ) from exc
    return psycopg, dict_row


@contextmanager
def get_db() -> Iterator[Any]:
    from inland_empire.settings import RuntimeStoreConfigurationError, postgres_url

    url = postgres_url()
    if not url:
        raise RuntimeStoreConfigurationError(
            "DATABASE_BACKEND=postgres requires DATABASE_URL or POSTGRES_URL."
        )
    psycopg, dict_row = _load_psycopg()
    conn = psycopg.connect(
        url,
        row_factory=dict_row,
        connect_timeout=POSTGRES_CONNECT_TIMEOUT_SECONDS,
    )
    try:
        yield conn
    finally:
        conn.close()
