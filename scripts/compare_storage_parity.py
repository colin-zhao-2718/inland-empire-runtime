from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC_DIR = SCRIPT_PROJECT_ROOT / "src"
if str(SCRIPT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_SRC_DIR))

from inland_empire.persistence.postgres import PARITY_PROBE_PATH
from inland_empire.persistence.postgres.connection import get_db
from inland_empire.persistence.postgres.runtime_store import _split_sql_statements

EXPECTED_USER_THOUGHT_ID = "uth_rain"


def run_postgres_activation_probe() -> dict[str, Any]:
    sql = PARITY_PROBE_PATH.read_text(encoding="utf-8")
    statements = _split_sql_statements(sql)
    with get_db() as conn:
        for statement in statements[:-1]:
            conn.execute(statement)
        row = conn.execute(statements[-1]).fetchone()
        conn.rollback()
    return dict(row) if row else {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled Postgres/pgvector activation parity probe."
    )
    parser.parse_args()
    result = run_postgres_activation_probe()
    if result.get("user_thought_id") != EXPECTED_USER_THOUGHT_ID:
        raise SystemExit(
            "Parity probe failed: "
            f"expected {EXPECTED_USER_THOUGHT_ID}, got {result!r}"
        )
    print(json.dumps({"status": "passed", "postgres": result}, indent=2, default=str))


if __name__ == "__main__":
    main()
