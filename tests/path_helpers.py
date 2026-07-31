from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestDataPaths:
    base_dir: Path
    source_data_dir: Path
    database_dir: Path
    thoughts_enriched_json: Path
    images_dir: Path
    chroma_dir: Path
    runtime_db: Path


def build_test_data_paths(
    base_dir: Path,
    *,
    db_name: str = "inland_empire.runtime.db",
    ensure_images: bool = True,
    ensure_chroma: bool = False,
) -> TestDataPaths:
    source_data_dir = base_dir / "source_data"
    database_dir = base_dir / "database"
    paths = TestDataPaths(
        base_dir=base_dir,
        source_data_dir=source_data_dir,
        database_dir=database_dir,
        thoughts_enriched_json=source_data_dir / "game_thought_definitions.json",
        images_dir=source_data_dir / "images",
        chroma_dir=database_dir / "chroma",
        runtime_db=database_dir / db_name,
    )
    paths.source_data_dir.mkdir(parents=True, exist_ok=True)
    paths.database_dir.mkdir(parents=True, exist_ok=True)
    if ensure_images:
        paths.images_dir.mkdir(parents=True, exist_ok=True)
    if ensure_chroma:
        paths.chroma_dir.mkdir(parents=True, exist_ok=True)
    return paths


def build_runtime_test_paths(
    base_dir: Path,
    *,
    db_name: str = "inland_empire.runtime.db",
) -> TestDataPaths:
    return build_test_data_paths(base_dir, db_name=db_name)


def build_content_test_paths(
    base_dir: Path,
    *,
    db_name: str = "inland_empire.runtime.db",
    ensure_chroma: bool = False,
) -> TestDataPaths:
    return build_test_data_paths(
        base_dir,
        db_name=db_name,
        ensure_images=True,
        ensure_chroma=ensure_chroma,
    )


def build_project_audit_paths(
    base_dir: Path,
    *,
    db_name: str = "inland_empire.runtime.db",
) -> TestDataPaths:
    return build_test_data_paths(
        base_dir,
        db_name=db_name,
        ensure_images=False,
        ensure_chroma=False,
    )
