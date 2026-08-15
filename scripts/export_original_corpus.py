#!/usr/bin/env python3
"""Move the third-party original corpus out of the distributable tree.

The runtime is clean-room first (docs §8): the default experience ships with
the original voice pack (packaged with the wheel under
`src/inland_empire/lore/data/original_voice_pack.json`, loaded via
importlib.resources). The Disco Elysium dialogue corpus (skill_dialogues.json)
and game thought images live in data/source_data only as optional,
user-imported material. This script moves them to data/original/ (untracked)
so the repo can be distributed without them.

Usage:
    .venv/bin/python scripts/export_original_corpus.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA_DIR = PROJECT_ROOT / "data" / "source_data"
ORIGINAL_DIR = PROJECT_ROOT / "data" / "original"
CHROMA_PATH = PROJECT_ROOT / "data" / "database" / "chroma"

TARGET_LABELS = ["skill_dialogues.json", "images"]


def _purge_skill_dialogues_collection(chroma_path: Path) -> None:
    """Delete the derived Chroma lore collection so an exported install runs
    clean-room (the corpus JSON is gone, and so is its embedded cache).

    A missing collection is idempotent success; any other failure raises so
    the export aborts before files are moved (never a silent partial export).
    """
    try:
        import chromadb
    except ImportError:
        if chroma_path.exists():
            raise RuntimeError(
                "chromadb unavailable but a Chroma data dir exists at "
                f"{chroma_path}; refusing to export with an unverified lore cache"
            ) from None
        print("[skip] chromadb unavailable and no Chroma data dir; nothing to purge")
        return
    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        client.delete_collection("skill_dialogues")
    except Exception as exc:
        message = str(exc).lower()
        if "does not exist" in message or "not found" in message:
            print("[ok] skill_dialogues collection already absent")
            return
        raise
    print("[purged] Chroma collection 'skill_dialogues' (derived lore cache)")


def main() -> int:
    # Fail closed on destination collisions: a third-party file sitting in
    # data/original while the source is still present is ambiguous, so abort
    # before purging or moving anything.
    collisions = [
        label
        for label in TARGET_LABELS
        if (SOURCE_DATA_DIR / label).exists() and (ORIGINAL_DIR / label).exists()
    ]
    if collisions:
        print(
            "[error] destination collision; refusing to export: "
            + ", ".join(collisions)
        )
        return 1

    # Purge first: if the cache cannot be cleared, abort before moving anything.
    try:
        _purge_skill_dialogues_collection(CHROMA_PATH)
    except Exception as exc:
        print(f"[error] export aborted: could not purge derived lore cache: {exc}")
        return 1
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    moved_any = False
    # Resolve targets at call time so callers/tests can redirect the dirs.
    for label in TARGET_LABELS:
        source = SOURCE_DATA_DIR / label
        destination = ORIGINAL_DIR / label
        if not source.exists():
            print(f"[skip] {label}: not present in source_data")
            continue
        if destination.exists():
            print(f"[exists] {label}: already in {destination}")
            continue
        if source.is_dir():
            shutil.move(str(source), str(destination))
        else:
            shutil.move(str(source), str(destination))
        print(f"[moved] {label} -> {destination}")
        moved_any = True

    if not moved_any:
        print("Original corpus is already exported; nothing to do.")
    print()
    print("To re-import (optional): move the files back to data/source_data/ and")
    print("re-run bootstrap: .venv/bin/python scripts/bootstrap_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
