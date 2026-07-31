"""Postgres foundation artifacts.

The current runtime still imports through ``persistence.sqlite_store``. Files in
this package document and validate the future Neon Postgres/pgvector boundary;
they are not an application repository implementation yet.
"""

from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("001_neon_foundation.sql")
PARITY_PROBE_PATH = Path(__file__).parent / "probes" / "thought_activation_parity.sql"

__all__ = ["PARITY_PROBE_PATH", "SCHEMA_PATH"]
