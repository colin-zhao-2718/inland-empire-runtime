"""Explicitly rebuild the derived SQLite conversation FTS index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.persistence import runtime_store as database
from inland_empire.settings import DB_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild the derived FTS5 index over saved chat messages."
    )
    parser.add_argument(
        "--db-path",
        default=str(DB_PATH),
        help="SQLite runtime database path.",
    )
    args = parser.parse_args()
    database.set_db_path(args.db_path)
    database.init_db()
    status = database.rebuild_conversation_fts()
    print(
        "conversation_fts "
        f"status={status['status']} tokenizer={status['tokenizer']} "
        f"fingerprint={status['stored_fingerprint']}"
    )


if __name__ == "__main__":
    main()
