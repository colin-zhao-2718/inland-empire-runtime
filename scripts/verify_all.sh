#!/usr/bin/env bash
# Local verification gates, mirroring CI (.github/workflows/ci.yml).
# Fast checks first; the full test suite last. Usage: scripts/verify_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/ruff check src tests
.venv/bin/mypy
.venv/bin/vulture src --min-confidence 80
find src tests -name '*.py' -print | xargs .venv/bin/python -m py_compile
.venv/bin/pytest tests -q
echo "verify_all: OK"
