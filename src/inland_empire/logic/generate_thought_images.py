import argparse
import base64
import json
import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import chromadb
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from inland_empire.config import llm_http_timeout_seconds
from inland_empire.settings import (
    CHROMA_PATH,
    DB_PATH,
    IMAGES_DIR,
    ensure_backend_on_path,
)

ensure_backend_on_path()
from inland_empire.llm import transport
from inland_empire.llm.providers import chat as chat_provider
from inland_empire.logic.thought_reference_seed import REFERENCE_COLLECTION_NAME
from inland_empire.observability.trace_logging import llm_trace_logger, log_trace
from inland_empire.utils.thought_identity import thought_image_filename

IMAGE_DIR = IMAGES_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _workflow_json() -> dict[str, Any]:
    workflow_path = chat_provider.workflow_path()
    if workflow_path is None:
        raise ValueError(
            "Missing workflow_path for ComfyUI image generation "
            "(set LLM_IMAGE_WORKFLOW_PATH)."
        )
    if not workflow_path.exists():
        raise FileNotFoundError(
            f"Configured workflow_path does not exist: {workflow_path}"
        )
    data = json.loads(workflow_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"Workflow file must contain a JSON object: {workflow_path}"
        )
    return data


def _prompt_node_id(workflow: dict[str, Any]) -> str:
    for node_id, node in workflow.items():
        title = str((node.get("_meta") or {}).get("title") or "").lower()
        if "positive prompt" in title:
            return str(node_id)
    raise ValueError("Could not find the positive prompt node in the workflow JSON")


def _seed_node_id(workflow: dict[str, Any]) -> str:
    for node_id, node in workflow.items():
        if str(node.get("class_type") or "") == "KSampler":
            return str(node_id)
    raise ValueError("Could not find the KSampler node in the workflow JSON")


def _patched_workflow(*, prompt: str, size: str) -> dict[str, Any]:
    workflow = _workflow_json()
    prompt_node_id = _prompt_node_id(workflow)
    seed_node_id = _seed_node_id(workflow)

    workflow[prompt_node_id].setdefault("inputs", {})
    workflow[prompt_node_id]["inputs"]["text"] = prompt

    workflow[seed_node_id].setdefault("inputs", {})
    workflow[seed_node_id]["inputs"]["seed"] = int(
        uuid.uuid4().int % 1_000_000_000_000_000
    )

    if "x" in size:
        width_text, height_text = size.lower().split("x", 1)
        try:
            width = int(width_text)
            height = int(height_text)
        except ValueError:
            return workflow

        for node in workflow.values():
            if str(node.get("class_type") or "") != "EmptySD3LatentImage":
                continue
            inputs = node.setdefault("inputs", {})
            if "width" in inputs:
                inputs["width"] = width
            if "height" in inputs:
                inputs["height"] = height

    return workflow


def _encode_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    return {
        "data": [
            {
                "b64_json": base64.b64encode(image_bytes).decode("ascii"),
            }
        ]
    }


def _comfyui_generate_image_once(
    *,
    prompt: str,
    size: str,
) -> dict[str, Any]:
    base_url = chat_provider.image_model_base_url().rstrip("/")
    if not base_url:
        raise ValueError("Missing image_model_base_url for ComfyUI image generation")

    queue_payload = {
        "prompt": _patched_workflow(prompt=prompt, size=size),
        "client_id": str(uuid.uuid4()),
    }
    queue_response = requests.post(
        f"{base_url}/prompt",
        headers={"Content-Type": "application/json"},
        json=queue_payload,
        timeout=llm_http_timeout_seconds(),
    )
    if queue_response.status_code >= 400:
        raise RuntimeError(
            "ComfyUI image workflow queue error "
            f"{queue_response.status_code}: {queue_response.text}"
        )
    queue_data = queue_response.json()
    prompt_id = str(queue_data.get("prompt_id") or "").strip()
    if not prompt_id:
        raise RuntimeError(
            f"ComfyUI queue response did not return prompt_id: {queue_data}"
        )

    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        history_response = requests.get(f"{base_url}/history/{prompt_id}", timeout=120)
        if history_response.status_code >= 400:
            raise RuntimeError(
                "ComfyUI image workflow history error "
                f"{history_response.status_code}: {history_response.text}"
            )
        history_data = history_response.json()
        prompt_history = history_data.get(prompt_id) if isinstance(history_data, dict) else None
        if prompt_history and prompt_history.get("outputs"):
            for output in (prompt_history.get("outputs") or {}).values():
                images = output.get("images") or []
                if not images:
                    continue
                image = images[0]
                filename = str(image.get("filename") or "").strip()
                subfolder = str(image.get("subfolder") or "").strip()
                folder_type = str(image.get("type") or "output").strip()
                query = (
                    f"filename={quote(filename, safe='')}"
                    f"&subfolder={quote(subfolder, safe='')}"
                    f"&type={quote(folder_type, safe='')}"
                )
                image_response = requests.get(
                    f"{base_url}/view?{query}",
                    timeout=120,
                )
                if image_response.status_code >= 400:
                    raise RuntimeError(
                        "ComfyUI image workflow fetch error "
                        f"{image_response.status_code}: {image_response.text[:200]}"
                    )
                return _encode_image_bytes(image_response.content)
        time.sleep(1.0)

    raise TimeoutError(
        f"Timed out waiting for ComfyUI image result for prompt_id={prompt_id}"
    )


def generate_image_once(
    *,
    model: str,
    prompt: str,
    n: int,
    size: str,
    response_format: str,
) -> dict[str, Any]:
    if chat_provider.workflow_path() is not None:
        data = _comfyui_generate_image_once(prompt=prompt, size=size)
        log_trace(
            llm_trace_logger,
            "image_response",
            {
                "provider": transport._client.provider_name,
                "model": model,
                "response": data,
            },
        )
        return data

    if chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC:
        raise ValueError(
            "Anthropic protocol does not support image generation. "
            "Configure a ComfyUI workflow (LLM_IMAGE_WORKFLOW_PATH) or use an "
            "OpenAI-compatible image provider."
        )

    del n, response_format
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image"],
        "stream": False,
    }
    if size:
        payload["image_config"] = {"size": size}

    log_trace(
        llm_trace_logger,
        "image_request",
        {
            "provider": transport._client.provider_name,
            "model": model,
            "prompt": prompt,
            "size": size,
        },
    )
    url, headers, label = transport._client._chat_endpoint()
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"{label} image error {response.status_code}: {response.text}"
        )
    data = response.json()
    log_trace(
        llm_trace_logger,
        "image_response",
        {
            "provider": transport._client.provider_name,
            "model": model,
            "status_code": response.status_code,
            "response": data,
        },
    )
    return data


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def generate_thought_image(detailed_prompt: str, output_path: str) -> str:
    """
    Generate an Expressionist thought image through the configured image model.
    """
    try:
        style_prefix = (
            "In a distinct, emotionally charged Expressionist oil painting style. "
            "Visible, chaotic brushstrokes, heavy texture, conceptual art. "
            "AVOID photorealism, avoid 3D rendering, avoid clean lines, avoid digital polish. "
        )
        final_prompt = f"{style_prefix}{detailed_prompt}"

        data = generate_image_once(
            model=chat_provider.image_model(),
            prompt=final_prompt,
            n=1,
            size="768x1024",
            response_format="b64_json",
        )
        image_bytes: bytes | None = None

        if data.get("data") and isinstance(data["data"], list):
            first = data["data"][0]
            b64_data = first.get("b64_json") or first.get("image_base64")
            image_url = first.get("url")
            if b64_data:
                image_bytes = base64.b64decode(b64_data)
            elif image_url:
                img_resp = requests.get(image_url, timeout=120)
                if img_resp.status_code < 400:
                    image_bytes = img_resp.content

        if not image_bytes and data.get("images") and isinstance(data["images"], list):
            candidate = data["images"][0]
            if isinstance(candidate, str):
                image_bytes = base64.b64decode(candidate)

        if not image_bytes:
            choices = data.get("choices") or []
            if choices:
                message = choices[0].get("message", {}) or {}
                for image in message.get("images") or []:
                    image_url = image.get("image_url") or image.get("imageUrl") or {}
                    raw_url = image_url.get("url") if isinstance(image_url, dict) else ""
                    if not raw_url:
                        continue
                    if raw_url.startswith("data:") and "," in raw_url:
                        image_bytes = base64.b64decode(raw_url.split(",", 1)[1])
                        break
                    if raw_url.startswith(("http://", "https://")):
                        img_resp = requests.get(raw_url, timeout=120)
                        if img_resp.status_code < 400:
                            image_bytes = img_resp.content
                            break

        if image_bytes:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(image_bytes)
            return output_path

        logger.error(f"Image response format unexpected: {data}")
        return ""

    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        return ""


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
