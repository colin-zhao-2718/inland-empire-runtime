import argparse
import json
import shutil
import sys
from pathlib import Path

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC_DIR = SCRIPT_PROJECT_ROOT / "src"
if str(SCRIPT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_SRC_DIR))

import chromadb

from inland_empire.llm.local_embedding import (
    embedding_fingerprint,
    get_local_embedding_function,
)
from inland_empire.logic.reseed_thought_triggers import (
    run_reseed as reseed_thought_references,
)
from inland_empire.logic.thought_reference_seed import (
    EMBEDDING_FINGERPRINT_METADATA_KEY,
    REFERENCE_COLLECTION_NAME,
    collection_embedding_metadata,
)
from inland_empire.lore.lore_store import LoreStore
from inland_empire.persistence import runtime_store as database
from inland_empire.settings import DATA_DIR, ensure_backend_on_path

ensure_backend_on_path()


def _source_data_dir(data_dir: Path) -> Path:
    return data_dir / "source_data"


def _database_dir(data_dir: Path) -> Path:
    return data_dir / "database"


def reset_runtime_storage(data_dir: Path) -> None:
    runtime_dir = _database_dir(data_dir)
    db_path = runtime_dir / "inland_empire.db"
    chroma_path = runtime_dir / "chroma"

    if db_path.exists():
        db_path.unlink()

    if chroma_path.exists():
        shutil.rmtree(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)


def init_empty_structures(data_dir: Path) -> None:
    database.init_db()

    client = chromadb.PersistentClient(path=str(_database_dir(data_dir) / "chroma"))
    embed_fn = get_local_embedding_function()
    embedding_metadata = {
        "hnsw:space": "cosine",
        EMBEDDING_FINGERPRINT_METADATA_KEY: json.dumps(
            embedding_fingerprint(), ensure_ascii=False, sort_keys=True
        ),
    }
    client.get_or_create_collection(
        name="user_thought_triggers",
        metadata={"hnsw:space": "cosine"},
    )
    client.get_or_create_collection(
        name="inland_empire_memories",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    client.get_or_create_collection(
        name=REFERENCE_COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata=collection_embedding_metadata(),
    )
    client.get_or_create_collection(
        name="skill_dialogues",
        embedding_function=embed_fn,
        metadata=embedding_metadata,
    )


def reseed_lore(data_dir: Path, batch_size: int) -> int:
    skill_dialogues = _source_data_dir(data_dir) / "skill_dialogues.json"
    if not skill_dialogues.exists():
        print(
            "[bootstrap] Skipping skill_dialogues: the source file contains "
            "third-party game dialogue and is not distributed with this repo. "
            "Copy it into data/source_data/ locally to seed the lore store.",
            file=sys.stderr,
        )
        return 0

    store = LoreStore(persist_dir=str(_database_dir(data_dir) / "chroma"))
    return store.build_from_json(str(skill_dialogues), batch_size=batch_size)


def verify_counts(data_dir: Path) -> None:
    conn = database.get_db()
    cur = conn.cursor()
    for table in [
        "users",
        "user_profiles",
        "thought_definitions",
        "user_thoughts",
        "user_skills",
        "chat_messages",
    ]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"sqlite.{table}={cur.fetchone()[0]}")
    conn.close()

    client = chromadb.PersistentClient(path=str(_database_dir(data_dir) / "chroma"))
    for col in [
        "skill_dialogues",
        REFERENCE_COLLECTION_NAME,
        "user_thought_triggers",
        "inland_empire_memories",
    ]:
        c = client.get_collection(col)
        print(f"chroma.{col}={c.count()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reset and bootstrap Inland Empire runtime data stores."
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="Path to backend data directory.",
    )
    parser.add_argument(
        "--skip-reset",
        action="store_true",
        help="Do not delete existing DB/Chroma runtime data.",
    )
    parser.add_argument(
        "--skip-thoughts",
        action="store_true",
        help="Do not reseed thought_definitions / thought_reference_corpus.",
    )
    parser.add_argument(
        "--skip-lore",
        action="store_true",
        help="Do not reseed skill_dialogues from skill_dialogues.json.",
    )
    parser.add_argument(
        "--lore-batch-size",
        type=int,
        default=100,
        help="Batch size used when reseeding skill_dialogues.",
    )
    parser.add_argument(
        "--force-thought-rebuild",
        action="store_true",
        help="Force rebuilding thought_reference_corpus even if ids/version match.",
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    database.set_db_path(str(_database_dir(data_dir) / "inland_empire.db"))

    print(f"[bootstrap] data_dir={data_dir}")
    if not args.skip_reset:
        print("[bootstrap] reset runtime storage")
        reset_runtime_storage(data_dir)

    print("[bootstrap] initialize empty schema/collections")
    init_empty_structures(data_dir)
    print("[bootstrap] rebuild conversation FTS index")
    fts_status = database.rebuild_conversation_fts()
    print(
        "[bootstrap] conversation FTS "
        f"status={fts_status['status']} tokenizer={fts_status['tokenizer']}"
    )

    if not args.skip_thoughts:
        print("[bootstrap] reseed thought_definitions + thought_reference_corpus")
        thought_summary = reseed_thought_references(
            source_json=_source_data_dir(data_dir) / "game_thought_definitions.json",
            chroma_path=_database_dir(data_dir) / "chroma",
            image_dir=_source_data_dir(data_dir) / "images",
            db_path=_database_dir(data_dir) / "inland_empire.db",
            force_rebuild=args.force_thought_rebuild,
        )
        print(
            "[bootstrap] reference thoughts "
            f"sqlite_seeded={thought_summary['sqlite_seeded']} "
            f"chroma_rebuilt={thought_summary['reference_corpus']['rebuilt']} "
            f"reason={thought_summary['reference_corpus']['reason']}"
        )

    if not args.skip_lore:
        print("[bootstrap] reseed skill_dialogues")
        total = reseed_lore(data_dir, batch_size=args.lore_batch_size)
        print(f"[bootstrap] skill_dialogues loaded={total}")

    print("[bootstrap] verify")
    verify_counts(data_dir)


if __name__ == "__main__":
    main()
