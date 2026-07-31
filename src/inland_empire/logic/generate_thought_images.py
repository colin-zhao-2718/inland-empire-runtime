import argparse
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import chromadb

from inland_empire.settings import (
    CHROMA_PATH,
    DB_PATH,
    IMAGES_DIR,
    ensure_backend_on_path,
)

ensure_backend_on_path()
from inland_empire.llm.client import generate_thought_image
from inland_empire.logic.thought_reference_seed import REFERENCE_COLLECTION_NAME
from inland_empire.utils.thought_identity import thought_image_filename

IMAGE_DIR = IMAGES_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("InlandEmpire.ImageBatch")


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        LIMIT 1
        """,
        (table_name,),
    )
    return cursor.fetchone() is not None


def _reference_collection_snapshot(chroma_path: Path) -> dict[str, dict[str, Any]]:
    try:
        client = chromadb.PersistentClient(path=str(chroma_path))
        collection = client.get_collection(REFERENCE_COLLECTION_NAME)
    except Exception:
        return {}

    count = collection.count()
    if count == 0:
        return {}

    snapshot = collection.get(include=["documents", "metadatas"], limit=count)
    ids = snapshot.get("ids", []) or []
    documents = snapshot.get("documents", []) or []
    metadatas = snapshot.get("metadatas", []) or []
    result: dict[str, dict[str, Any]] = {}
    for index, thought_definition_id in enumerate(ids):
        result[str(thought_definition_id)] = {
            "document": documents[index] if index < len(documents) else "",
            "metadata": metadatas[index] if index < len(metadatas) else {},
        }
    return result


def _load_game_seeded_image_tasks(
    *,
    db_path: Path,
    chroma_path: Path,
    image_dir: Path,
) -> list[dict[str, Any]]:
    conn = _open_readonly_db(db_path)
    try:
        if not _table_exists(conn, "thought_definitions"):
            return []

        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT *
            FROM thought_definitions
            WHERE source_type = 'game_seeded'
            ORDER BY name ASC
            """
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    reference_snapshot = _reference_collection_snapshot(chroma_path)
    tasks: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        thought_definition_id = str(record["thought_definition_id"])
        reference_entry = reference_snapshot.get(thought_definition_id, {})
        reference_metadata = reference_entry.get("metadata", {}) or {}

        image_url = str(record.get("image_url") or "").strip()
        if image_url.startswith("/images/"):
            output_filename = image_url.removeprefix("/images/")
        else:
            output_filename = thought_image_filename(
                str(record.get("english_name") or "")
            )
            if not output_filename:
                output_filename = f"{thought_definition_id}.png"
            image_url = f"/images/{output_filename}"

        prompt = str(record.get("image_prompt") or "").strip()
        tasks.append(
            {
                "thought_definition_id": thought_definition_id,
                "name": str(record.get("name") or "未知思维"),
                "english_name": str(record.get("english_name") or ""),
                "prompt": prompt,
                "image_url": image_url,
                "output_filename": output_filename,
                "output_path": str(image_dir / output_filename),
                "semantic_text_version": str(record.get("semantic_text_version") or ""),
                "reference_present": bool(reference_entry),
                "reference_semantic_text_version": str(
                    reference_metadata.get("semantic_text_version") or ""
                ),
            }
        )
    return tasks


def run_definition_driven_generation(
    *,
    db_path: Path = DB_PATH,
    chroma_path: Path = CHROMA_PATH,
    image_dir: Path = IMAGE_DIR,
    dry_run: bool = False,
    limit: int | None = None,
    sleep_seconds: float = 7.0,
    min_existing_bytes: int = 1024,
) -> dict[str, Any]:
    print("🎨 [思维视觉化工程 v4.0 - Definition Truth 模式] 启动...")
    if dry_run:
        print("🧪 当前模式: dry-run（只读 SQLite/Chroma，不生成图片文件）")

    image_dir.mkdir(parents=True, exist_ok=True)
    tasks = _load_game_seeded_image_tasks(
        db_path=db_path,
        chroma_path=chroma_path,
        image_dir=image_dir,
    )
    if limit is not None:
        tasks = tasks[: max(limit, 0)]

    print(f"📦 从 SQLite thought_definitions 加载了 {len(tasks)} 个 game_seeded 条目。")
    print("🧭 runtime truth 提示: 本脚本不会读取或写入 user_thoughts / user_skills。")

    generated_count = 0
    skipped_existing = 0
    skipped_missing_prompt = 0
    failed_count = 0
    pending_generation: list[str] = []
    failed_definitions: list[str] = []

    for index, task in enumerate(tasks, start=1):
        output_path = task["output_path"]
        prompt = task["prompt"]
        thought_name = task["name"]

        if (
            os.path.exists(output_path)
            and os.path.getsize(output_path) > min_existing_bytes
        ):
            skipped_existing += 1
            continue

        if not prompt:
            print(f"  [{index}/{len(tasks)}] ⚠️ 跳过: {thought_name} (无 image_prompt)")
            skipped_missing_prompt += 1
            continue

        if dry_run:
            print(f"  [{index}/{len(tasks)}] 🧪 待生成: {thought_name}")
            pending_generation.append(task["thought_definition_id"])
            continue

        print(f"  [{index}/{len(tasks)}] 🖌️ 正在绘制: {thought_name}...")
        try:
            result_path = generate_thought_image(prompt, output_path)
            if (
                result_path
                and os.path.exists(output_path)
                and os.path.getsize(output_path) > 0
            ):
                print(f"    ✅ 成功保存: {task['output_filename']}")
                generated_count += 1
            else:
                print(f"    ⚠️ 生成失败: {thought_name}")
                failed_count += 1
                failed_definitions.append(task["thought_definition_id"])

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        except Exception as exc:
            failed_count += 1
            failed_definitions.append(task["thought_definition_id"])
            if "429" in str(exc):
                print("    🛑 再次触发限额 (429)，任务暂停。请稍后再试。")
                break
            print(f"    ❌ 失败: {thought_name}. 错误: {exc}")

    summary = {
        "dry_run": dry_run,
        "reads": {
            "definition_truth": "sqlite.thought_definitions",
            "runtime_truth": None,
            "reference_index": REFERENCE_COLLECTION_NAME,
            "legacy_runtime_source": None,
        },
        "writes": {
            "image_files": not dry_run,
            "definition_truth": False,
            "runtime_truth": False,
        },
        "task_count": len(tasks),
        "generated_count": generated_count,
        "skipped_existing": skipped_existing,
        "skipped_missing_prompt": skipped_missing_prompt,
        "failed_count": failed_count,
        "pending_generation": pending_generation,
        "failed_definitions": failed_definitions,
        "tasks": tasks,
    }

    print("\n🏁 任务进度报告：")
    print(f"   - 本次新成功: {generated_count}")
    print(f"   - 跳过(已存在): {skipped_existing}")
    print(f"   - 跳过(缺少提示词): {skipped_missing_prompt}")
    if dry_run:
        print(f"   - dry-run 待生成: {len(pending_generation)}")
    print(f"   - 图片库总计: {len(os.listdir(image_dir))} 张")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate thought images from SQLite thought_definitions. "
            "Game thought definition truth comes from SQLite; reference metadata is read from "
            "thought_reference_corpus when available."
        )
    )
    parser.add_argument(
        "--db-path",
        default=str(DB_PATH),
        help="Path to the SQLite runtime database.",
    )
    parser.add_argument(
        "--chroma-path",
        default=str(CHROMA_PATH),
        help="Path to the Chroma persistence directory.",
    )
    parser.add_argument(
        "--image-dir",
        default=str(IMAGE_DIR),
        help="Path to the generated image directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview image generation tasks without calling the image model or writing files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of game_seeded definitions to process.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=7.0,
        help="Delay between successful image generations.",
    )
    return parser.parse_args()


def main() -> dict[str, Any]:
    args = parse_args()
    summary = run_definition_driven_generation(
        db_path=Path(args.db_path),
        chroma_path=Path(args.chroma_path),
        image_dir=Path(args.image_dir),
        dry_run=bool(args.dry_run),
        limit=args.limit,
        sleep_seconds=float(args.sleep_seconds),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
