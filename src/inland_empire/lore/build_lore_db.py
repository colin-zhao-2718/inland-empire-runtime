"""
一次性构建脚本 — 将 skill_dialogues.json 导入 ChromaDB 向量库。

用法: uv run python -m inland_empire.lore.build_lore_db
"""

import logging
import os
import sys

# 配置日志输出到控制台
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from inland_empire.lore.lore_store import LoreStore
from inland_empire.settings import SKILL_DIALOGUES_JSON, ensure_backend_on_path

ensure_backend_on_path()


def main():
    json_path = str(SKILL_DIALOGUES_JSON)

    if not os.path.exists(json_path):
        print(f"ERROR: {json_path} not found. Run reference/parse_game_text.py first.")
        sys.exit(1)

    store = LoreStore()
    count = store.build_from_json(json_path, batch_size=100)

    print("\n=== Build Complete ===")
    print(f"Total dialogues indexed: {count}")

    # Quick sanity check
    print("\n=== Sanity Check ===")
    test_queries = [
        ("Authority", "你在挑战我的权威"),
        ("Inland Empire", "这个地方让我感到不安"),
        ("Empathy", "他看起来很伤心"),
    ]
    for skill, query in test_queries:
        results = store.query(skill, query, n=2)
        print(f"\n{skill} | '{query}':")
        for r in results:
            print(
                f"  [{r['check_result']}] (rel={r['relevance']}) {r['dialogue'][:80]}..."
            )


if __name__ == "__main__":
    main()
