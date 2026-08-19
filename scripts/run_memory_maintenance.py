"""Drain durable memory-maintenance jobs outside the response path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.memory_runtime import MemoryMaintenanceWorker
from inland_empire.persistence import runtime_store as database
from inland_empire.settings import DB_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run queued post-persist memory maintenance jobs."
    )
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Stop after this many claimed jobs; default drains currently ready jobs.",
    )
    args = parser.parse_args()
    database.set_db_path(args.db_path)
    database.init_db()
    summary = MemoryMaintenanceWorker().run_until_idle(max_jobs=args.max_jobs)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
