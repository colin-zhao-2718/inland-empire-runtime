"""
游戏台词向量库 — 基于 ChromaDB 的技能对话检索。

将解析好的 skill_dialogues.json 嵌入向量库，
运行时按技能名过滤 + 语义搜索，返回最相关的游戏原版台词和上下文。
"""

import json
import logging
import time
from typing import Any

import chromadb

from inland_empire.llm.client import get_chroma_embedding_function
from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.observability.trace_logging import log_trace, vector_trace_logger
from inland_empire.settings import CHROMA_PATH

logger = logging.getLogger("InlandEmpire.Lore")


class LoreStore:
    """游戏台词向量库。

    - document = 台词本身（用于 embedding 检索，精准）
    - metadata = skill_en, check_result, context（存储完整上下文，丰富）
    """

    COLLECTION_NAME = "skill_dialogues"
    EMBEDDING_FINGERPRINT_METADATA_KEY = "embedding_fingerprint_json"

    def __init__(self, persist_dir: str | None = None):
        if persist_dir is None:
            persist_dir = str(CHROMA_PATH)
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Try to use the configured embeddings provider, fallback to Chroma default.
        self.embedding_function = None
        try:
            self.embedding_function = get_chroma_embedding_function()
        except Exception as e:
            logger.warning(
                f"Failed to init configured embeddings: {e}. Using Chroma default."
            )

        try:
            self.collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self.embedding_function,
                metadata=self._collection_metadata(),
            )
        except ValueError as e:
            if "already exists" in str(e) or "conflict" in str(e).lower():
                logger.warning(
                    f"Embedding function conflict for {self.COLLECTION_NAME}. Re-creating collection..."
                )
                self.client.delete_collection(self.COLLECTION_NAME)
                self.collection = self.client.create_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self.embedding_function,
                    metadata=self._collection_metadata(),
                )
            else:
                raise e
        logger.info(
            f"LoreStore initialized: {self.collection.count()} dialogues in '{self.COLLECTION_NAME}'"
        )

    def build_from_json(self, json_path: str, batch_size: int = 32) -> int:
        """从 skill_dialogues.json 批量导入台词到 ChromaDB。

        优化策略：
        - Document = context_before 的拼接（用于情境匹配）
        - Metadata = 包含原始 dialogue, check_result, context_after 等
        """
        with open(json_path, encoding="utf-8") as f:
            dialogues = json.load(f)

        # 清空旧数据
        if self.collection.count() > 0:
            logger.info(f"Clearing existing {self.collection.count()} records...")
            self.client.delete_collection(self.COLLECTION_NAME)
            self.collection = self.client.create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self.embedding_function,
                metadata=self._collection_metadata(),
            )

        total = len(dialogues)
        total_batches = max((total + batch_size - 1) // batch_size, 1)
        logger.info(f"Building context-aware lore store from {total} dialogues...")
        print(
            f"[lore] building skill_dialogues from {total} records "
            f"in {total_batches} batches (batch_size={batch_size})",
            flush=True,
        )

        for start in range(0, total, batch_size):
            batch = dialogues[start : start + batch_size]
            batch_number = (start // batch_size) + 1

            ids = []
            documents = []
            metadatas = []

            for idx, d in enumerate(batch):
                global_idx = start + idx

                # 策略：取 context_before 的最后几句作为“触发情境”
                # 如果没有上下文，则退而求其次使用台词本身
                ctx_before = d.get("context_before", [])
                trigger_context = (
                    "\n".join(ctx_before[-3:]) if ctx_before else d["dialogue"]
                )

                ids.append(f"dialogue_{global_idx}")
                documents.append(trigger_context)
                metadatas.append(
                    {
                        "skill_cn": d["skill_cn"],
                        "skill_en": d["skill_en"],
                        "check_result": d["check_result"],
                        "dialogue": d["dialogue"],  # 台词现在是载荷，不是检索主体
                        "subtype": d.get("subtype") or "",
                        "context_after": json.dumps(
                            d.get("context_after", []), ensure_ascii=False
                        ),
                    }
                )

            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )

            loaded = min(start + batch_size, total)
            logger.info(f"  Loaded {loaded}/{total} context-response pairs")
            print(
                f"[lore] batch {batch_number}/{total_batches} complete "
                f"({loaded}/{total})",
                flush=True,
            )
            time.sleep(0.5)  # API 模式下可以缩短等待时间

        return self.collection.count()

    def _collection_metadata(self) -> dict[str, str]:
        return {
            "hnsw:space": "cosine",
            self.EMBEDDING_FINGERPRINT_METADATA_KEY: json.dumps(
                embedding_fingerprint(), ensure_ascii=False, sort_keys=True
            ),
        }

    def query(
        self,
        skill_en: str,
        user_message: str,
        check_result: str = None,  # 支持按骰子结果过滤
        n: int = 3,
    ) -> list[dict[str, Any]]:
        """按技能名 + 判定结果过滤 + 情境语义搜索。"""
        if self.collection.count() == 0:
            return []

        # 核心优化：手动生成 Embedding 以绕开 ChromaDB 的 Rust 兼容性问题
        query_embeddings = None
        if self.embedding_function:
            # 确保返回的是干净的 List[List[float]]
            raw_embeddings = self.embedding_function.embed_query(user_message)
            query_embeddings = [raw_embeddings]

        # 构建符合 ChromaDB 规范的多条件过滤
        where_clause = {"skill_en": skill_en}
        if check_result:
            where_clause = {
                "$and": [
                    {"skill_en": {"$eq": skill_en}},
                    {"check_result": {"$eq": check_result}},
                ]
            }

        # 如果有手动生成的向量，使用 query_embeddings；否则回退到 query_texts
        if query_embeddings:
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=min(n, self.collection.count()),
                where=where_clause,
            )
        else:
            results = self.collection.query(
                query_texts=[user_message],
                n_results=min(n, self.collection.count()),
                where=where_clause,
            )

        log_trace(
            vector_trace_logger,
            "lore_store_query",
            {
                "collection": self.COLLECTION_NAME,
                "skill_en": skill_en,
                "user_message": user_message,
                "check_result": check_result,
                "limit": n,
                "where_clause": where_clause,
                "used_embeddings": bool(query_embeddings),
                "documents": results.get("documents", [[]])[0] if results else [],
                "metadatas": results.get("metadatas", [[]])[0] if results else [],
                "distances": results.get("distances", [[]])[0] if results else [],
            },
        )

        matches = []
        if results and results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                distance = results["distances"][0][i] if results["distances"] else 1.0

                matches.append(
                    {
                        "matched_context": doc,  # 匹配到的前文
                        "dialogue": meta.get("dialogue", ""),  # 应该返回的台词
                        "check_result": meta.get("check_result", ""),
                        "context_after": json.loads(meta.get("context_after", "[]")),
                        "relevance": round(float(1.0 - distance), 3),
                    }
                )

        return matches

    def format_for_prompt(self, matches: list[dict], skill_cn: str) -> str:
        """将检索结果格式化为可注入 prompt 的文本。"""
        if not matches:
            return ""

        parts = [f"【{skill_cn} 原版游戏台词参考 — 请模仿此风格】"]
        for i, m in enumerate(matches, 1):
            # 显示上下文场景
            ctx = ""
            if m["context_before"]:
                # 只取最后2行上下文（避免 prompt 太长）
                recent_ctx = m["context_before"][-2:]
                ctx = "\n".join(f"  {line}" for line in recent_ctx)
                ctx = f"\n  [场景上下文]\n{ctx}\n"

            check = f"【{m['check_result']}】" if m["check_result"] != "被动" else ""
            parts.append(f"范例{i}:{ctx}  {skill_cn}{check} — {m['dialogue']}")

        return "\n".join(parts)

    def count(self) -> int:
        return self.collection.count()
