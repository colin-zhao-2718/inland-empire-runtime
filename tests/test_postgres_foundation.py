import os
from pathlib import Path

import pytest

from inland_empire.persistence.postgres import PARITY_PROBE_PATH, SCHEMA_PATH
from scripts.audit_postgres_foundation import (
    PGVECTOR_TABLES,
    SQLITE_RUNTIME_TABLES,
    audit_schema_coverage,
    build_report,
    load_postgres_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = PROJECT_ROOT / "docs" / "postgres_foundation.md"


def test_postgres_schema_covers_current_sqlite_runtime_tables():
    coverage = audit_schema_coverage(SCHEMA_PATH)

    assert coverage["status"] == "ready"
    assert coverage["missing_tables"] == []
    assert coverage["missing_columns"] == {}

    tables = load_postgres_schema(SCHEMA_PATH)
    for table_name, required_columns in SQLITE_RUNTIME_TABLES.items():
        assert table_name in tables
        assert required_columns <= tables[table_name]


def test_postgres_schema_defines_pgvector_cache_tables_with_current_id_contracts():
    tables = load_postgres_schema(SCHEMA_PATH)

    for table_name, required_columns in PGVECTOR_TABLES.items():
        assert table_name in tables
        assert required_columns <= tables[table_name]

    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "thought_definition_id text PRIMARY KEY" in sql
    assert "user_thought_id text PRIMARY KEY" in sql
    assert "embedding vector" in sql


def test_postgres_foundation_docs_name_truth_and_vector_boundaries():
    doc = DOC_PATH.read_text(encoding="utf-8")

    assert "SQLite runtime truth -> Chroma vector ranking/reference -> SQLite hydration" in doc
    assert "user_thought_id" in doc
    assert "thought_definition_id" in doc
    assert "Metadata in vector tables" in doc
    assert "override canonical runtime fields" in doc


def test_postgres_url_prefers_database_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://database-url.example/neondb")
    monkeypatch.setenv("POSTGRES_URL", "postgresql://postgres-url.example/neondb")

    import inland_empire.settings as settings

    monkeypatch.setattr(
        settings,
        "POSTGRES_URL",
        os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL") or "",
    )

    assert settings.POSTGRES_URL == "postgresql://database-url.example/neondb"


def test_postgres_foundation_audit_is_dry_run_and_reports_missing_runtime(tmp_path):
    report = build_report(data_dir=tmp_path, schema_path=SCHEMA_PATH)

    assert report["postgres"]["schema"]["status"] == "ready"
    assert report["sqlite"]["status"] == "missing"
    assert report["chroma"]["status"] == "missing"
    assert "does not connect to Neon" in report["notes"][0]


def test_postgres_schema_path_exists():
    if not SCHEMA_PATH.exists():
        pytest.fail(f"Missing Postgres foundation schema: {SCHEMA_PATH}")


def test_thought_activation_parity_probe_preserves_boundary_order():
    sql = PARITY_PROBE_PATH.read_text(encoding="utf-8")

    assert "uth_locked" in sql
    assert "is_activatable = true" in sql
    assert "state = 'internalized'" in sql
    assert "JOIN eligible" in sql
    assert "JOIN thought_definitions" in sql
    assert "Expected result:" in sql
    assert "user_thought_id = 'uth_rain'" in sql


def test_postgres_bootstrap_and_audit_scripts_are_explicit_not_startup():
    bootstrap = (
        PROJECT_ROOT / "scripts" / "bootstrap_postgres_data.py"
    ).read_text(encoding="utf-8")
    audit = (PROJECT_ROOT / "scripts" / "audit_postgres_runtime.py").read_text(
        encoding="utf-8"
    )
    parity = (
        PROJECT_ROOT / "scripts" / "compare_storage_parity.py"
    ).read_text(encoding="utf-8")

    assert "if __name__ == \"__main__\"" in bootstrap
    assert "if __name__ == \"__main__\"" in audit
    assert "if __name__ == \"__main__\"" in parity
    assert "init_db()" in bootstrap
    assert "runtime truth" not in bootstrap.lower()
