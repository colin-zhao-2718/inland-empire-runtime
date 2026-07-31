import argparse
import json
from pathlib import Path
from typing import Any

from inland_empire.settings import (
    CHROMA_PATH,
    DB_PATH,
    IMAGES_DIR,
    THOUGHTS_ENRICHED_JSON,
    ensure_backend_on_path,
)

ensure_backend_on_path()
from inland_empire.llm.local_embedding import get_local_embedding_function
from inland_empire.logic.thought_reference_seed import (
    reseed_game_seeded_thoughts,
)
from inland_empire.persistence import runtime_store as database
from inland_empire.utils.thought_identity import SEMANTIC_TEXT_VERSION

DEFAULT_CHROMA_PATH = CHROMA_PATH
DEFAULT_SOURCE_JSON = THOUGHTS_ENRICHED_JSON
DEFAULT_IMAGE_DIR = IMAGES_DIR
DEFAULT_DB_PATH = DB_PATH


def run_reseed(
    *,
    source_json: Path = DEFAULT_SOURCE_JSON,
    chroma_path: Path = DEFAULT_CHROMA_PATH,
    image_dir: Path = DEFAULT_IMAGE_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    force_rebuild: bool = False,
    semantic_text_version: str = SEMANTIC_TEXT_VERSION,
    embedding_function: Any | None = None,
) -> dict[str, Any]:
    database.set_db_path(str(db_path))
    embed_fn = embedding_function or get_local_embedding_function()
    return reseed_game_seeded_thoughts(
        source_json=source_json,
        chroma_path=chroma_path,
        image_dir=image_dir,
        embedding_function=embed_fn,
        force_rebuild=force_rebuild,
        semantic_text_version=semantic_text_version,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Seed game thought definitions into SQLite and rebuild the "
            "thought_reference_corpus collection when needed."
        )
    )
    parser.add_argument(
        "--source-json",
        default=str(DEFAULT_SOURCE_JSON),
        help="Path to game_thought_definitions.json.",
    )
    parser.add_argument(
        "--chroma-path",
        default=str(DEFAULT_CHROMA_PATH),
        help="Path to the Chroma persistence directory.",
    )
    parser.add_argument(
        "--image-dir",
        default=str(DEFAULT_IMAGE_DIR),
        help="Path to the generated thought image directory.",
    )
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="Path to the SQLite runtime database.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding thought_reference_corpus even if ids/version match.",
    )
    parser.add_argument(
        "--semantic-text-version",
        default=SEMANTIC_TEXT_VERSION,
        help="Semantic text version stored in SQLite and Chroma metadata.",
    )
    return parser.parse_args()


def main() -> dict[str, Any]:
    args = parse_args()
    summary = run_reseed(
        source_json=Path(args.source_json),
        chroma_path=Path(args.chroma_path),
        image_dir=Path(args.image_dir),
        db_path=Path(args.db_path),
        force_rebuild=args.force_rebuild,
        semantic_text_version=args.semantic_text_version,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
