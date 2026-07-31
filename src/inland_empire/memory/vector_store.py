import logging
import math
import os
import uuid
from datetime import datetime
from typing import Any

import chromadb

from inland_empire.observability.trace_logging import log_trace, vector_trace_logger
from inland_empire.persistence import runtime_store
from inland_empire.settings import CHROMA_PATH
from inland_empire.utils.thought_identity import (
    SEMANTIC_TEXT_VERSION,
    build_thought_semantic_text,
)

logger = logging.getLogger("InlandEmpire.Memory.Vector")
LEGACY_THOUGHT_TRIGGER_DUAL_READ_ENV = "ENABLE_LEGACY_THOUGHT_TRIGGER_DUAL_READ"
DEFAULT_CHROMA_DIR = CHROMA_PATH


def _truthy_env(name: str) -> bool:
    return str(os.getenv(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def vector_backend_name() -> str:
    return runtime_store.vector_backend_name()


def create_memory_store() -> Any:
    if runtime_store.vector_backend_name() == "pgvector":
        try:
            store = PgVectorMemoryStore()
            logger.info("pgvector memory store initialized.")
            return store
        except Exception as exc:
            if runtime_store.configured_backend() == "postgres":
                raise
            logger.warning("pgvector unavailable; falling back to Chroma: %s", exc)
    return ChromaMemoryStore()


def _vector_literal(values: list[float] | tuple[float, ...]) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


class PgVectorMemoryStore:
    """Vector ranking backed by Postgres + pgvector.

    Runtime truth still lives in Postgres tables. Vector table metadata remains a
    cache/debug hint and must not override hydrated runtime payloads.
    """

    def __init__(self):
        from inland_empire.llm.local_embedding import get_local_embedding_function
        from inland_empire.persistence.postgres.connection import get_db

        self.get_db = get_db
        self.embed_fn = get_local_embedding_function()
        self.enable_legacy_thought_trigger_debug = _truthy_env(
            LEGACY_THOUGHT_TRIGGER_DUAL_READ_ENV
        )
        with self.get_db() as conn:
            conn.execute("SELECT 1")

    def query_thought_triggers(
        self, message: str, user_id: str, n_results: int = 1
    ) -> dict | None:
        log_trace(
            vector_trace_logger,
            "legacy_thought_trigger_query_skipped",
            {
                "collection": "thought_triggers",
                "user_id": user_id,
                "message": message,
                "reason": "pgvector_runtime_has_no_legacy_collection",
            },
        )
        return None

    def query_user_thought_triggers(
        self,
        message: str,
        user_id: str,
        candidate_user_thought_ids: list[str],
        n_results: int = 1,
    ) -> dict | None:
        candidate_ids = list(dict.fromkeys(candidate_user_thought_ids))
        if not candidate_ids:
            return None

        query_embedding = _vector_literal(self.embed_fn.embed_query(message))
        with self.get_db() as conn:
            rows = conn.execute(
                """
                SELECT
                    user_thought_id,
                    document,
                    metadata,
                    1 - (embedding <=> %s::vector) AS score
                FROM user_thought_triggers
                WHERE user_id = %s
                  AND user_thought_id = ANY(%s)
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (query_embedding, user_id, candidate_ids, query_embedding, n_results),
            ).fetchall()

        result = None
        if rows:
            row = rows[0]
            result = {
                "id": row["user_thought_id"],
                "document": row["document"],
                "metadata": row["metadata"] or {},
                "score": float(row["score"]),
            }

        log_trace(
            vector_trace_logger,
            "user_thought_trigger_query",
            {
                "collection": "user_thought_triggers",
                "backend": "pgvector",
                "user_id": user_id,
                "message": message,
                "n_results": n_results,
                "candidate_user_thought_ids": candidate_ids,
                "used_embeddings": True,
                "result_id": result["id"] if result else None,
                "result_metadata": result["metadata"] if result else None,
                "result_score": result["score"] if result else None,
            },
        )
        return result

    def sync_user_thought_triggers(
        self, user_id: str, thoughts: list[dict[str, Any]]
    ) -> None:
        from inland_empire.llm.local_embedding import embedding_fingerprint

        desired_ids: set[str] = set()
        fingerprint = embedding_fingerprint()
        with self.get_db() as conn:
            for thought in thoughts:
                user_thought_id = thought.get("user_thought_id")
                if not user_thought_id:
                    continue
                state = ChromaMemoryStore._normalize_state(self, thought.get("state"))
                if state != "internalized":
                    continue

                desired_ids.add(user_thought_id)
                semantic_text_version = (
                    thought.get("semantic_text_version") or SEMANTIC_TEXT_VERSION
                )
                semantic_text = build_thought_semantic_text(
                    thought.get("name", ""),
                    thought.get("problem", ""),
                    thought.get("trigger_semantics", []),
                )
                metadata = {
                    "user_id": user_id,
                    "user_thought_id": user_thought_id,
                    "thought_definition_id": thought.get("thought_definition_id", ""),
                    "source_type": thought.get("source_type", ""),
                    "state": state,
                    "is_activatable": "true",
                    "semantic_text_version": semantic_text_version,
                }
                conn.execute(
                    """
                    INSERT INTO user_thought_triggers (
                        user_thought_id, user_id, thought_definition_id, document,
                        embedding, source_type, semantic_text_version, metadata,
                        embedding_fingerprint, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s::vector, %s, %s, %s::jsonb, %s::jsonb, now()
                    )
                    ON CONFLICT(user_thought_id) DO UPDATE SET
                        document = excluded.document,
                        embedding = excluded.embedding,
                        source_type = excluded.source_type,
                        semantic_text_version = excluded.semantic_text_version,
                        metadata = excluded.metadata,
                        embedding_fingerprint = excluded.embedding_fingerprint,
                        updated_at = now()
                    """,
                    (
                        user_thought_id,
                        user_id,
                        thought.get("thought_definition_id", ""),
                        semantic_text,
                        _vector_literal(self.embed_fn.embed_query(semantic_text)),
                        thought.get("source_type", ""),
                        semantic_text_version,
                        json_dumps(metadata),
                        json_dumps(fingerprint),
                    ),
                )

            if desired_ids:
                conn.execute(
                    """
                    DELETE FROM user_thought_triggers
                    WHERE user_id = %s AND NOT (user_thought_id = ANY(%s))
                    """,
                    (user_id, list(desired_ids)),
                )
            else:
                conn.execute(
                    "DELETE FROM user_thought_triggers WHERE user_id = %s",
                    (user_id,),
                )
            conn.commit()

    def add_dynamic_thought(self, user_id: str, thought_obj: Any):
        return None

    def add_memory(
        self,
        user_id: str,
        content: str,
        entities: list[str],
        emotion: str = "unknown",
        significance: float = 0.5,
        session_id: str | None = None,
    ) -> str:
        memory_id = str(uuid.uuid4())
        with self.get_db() as conn:
            conn.execute(
                """
                INSERT INTO memory_vectors (
                    memory_vector_id, user_id, document, embedding, entities,
                    emotion, significance, session_id, metadata
                ) VALUES (%s, %s, %s, %s::vector, %s, %s, %s, %s, '{}'::jsonb)
                """,
                (
                    memory_id,
                    user_id,
                    content,
                    _vector_literal(self.embed_fn.embed_query(content)),
                    entities,
                    emotion,
                    significance,
                    session_id or "default",
                ),
            )
            conn.commit()
        return memory_id

    def recall(self, query: str, user_id: str, limit: int = 5) -> list[dict[str, Any]]:
        query_embedding = _vector_literal(self.embed_fn.embed_query(query))
        with self.get_db() as conn:
            rows = conn.execute(
                """
                SELECT
                    document,
                    entities,
                    emotion,
                    significance,
                    created_at,
                    1 - (embedding <=> %s::vector) AS relevance
                FROM memory_vectors
                WHERE user_id = %s AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (query_embedding, user_id, query_embedding, limit),
            ).fetchall()
        return [
            {
                "content": row["document"],
                "relevance": round(float(row["relevance"]), 3),
                "entities": list(row["entities"] or []),
                "emotion": row["emotion"],
                "significance": float(row["significance"]),
                "timestamp": str(row["created_at"]),
            }
            for row in rows
        ]

    def get_timeline(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.get_db() as conn:
            rows = conn.execute(
                """
                SELECT document, entities, emotion, created_at
                FROM memory_vectors
                WHERE user_id = %s
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "content": row["document"],
                "entities": list(row["entities"] or []),
                "emotion": row["emotion"],
                "timestamp": str(row["created_at"]),
            }
            for row in rows
        ]

    def count(self) -> int:
        with self.get_db() as conn:
            row = conn.execute(
                "SELECT COUNT(*)::int AS count FROM memory_vectors"
            ).fetchone()
        return int(row["count"] or 0)


def json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class ChromaMemoryStore:
    """Persistent vector memory store backed by ChromaDB."""

    def __init__(self, persist_dir: str | None = None):
        if persist_dir is None:
            persist_dir = str(DEFAULT_CHROMA_DIR)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.user_thought_embedding_available = True
        self.enable_legacy_thought_trigger_debug = _truthy_env(
            LEGACY_THOUGHT_TRIGGER_DUAL_READ_ENV
        )
        self.thought_triggers = None

        self.embed_fn = None
        try:
            from inland_empire.llm.local_embedding import get_local_embedding_function

            self.embed_fn = get_local_embedding_function()
        except Exception as e:
            logger.warning(f"Failed to init embeddings for memory: {e}")

        # 1. 记忆集合
        try:
            self.collection = self.client.get_or_create_collection(
                name="inland_empire_memories",
                embedding_function=self.embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            logger.warning(f"Memory collection init warning: {e}")
            self.collection = self.client.get_collection(name="inland_empire_memories")

        # 2. 用户可激活思维索引（P0：只服务于运行时激活排序）
        try:
            self.user_thought_triggers = self.client.get_or_create_collection(
                name="user_thought_triggers",
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            logger.warning(f"User thought triggers collection init warning: {e}")
            self.user_thought_triggers = self.client.get_collection(
                name="user_thought_triggers"
            )

        logger.info(
            "ChromaDB initialized. Memories: %s, User triggers: %s, Legacy dual-read enabled: %s",
            self.collection.count(),
            self.user_thought_triggers.count(),
            self.enable_legacy_thought_trigger_debug,
        )

    def query_thought_triggers(
        self, message: str, user_id: str, n_results: int = 1
    ) -> dict | None:
        """
        探测语义契合的思维。包含原著思维与属于当前用户的动态思维。
        """
        if not self.enable_legacy_thought_trigger_debug:
            log_trace(
                vector_trace_logger,
                "legacy_thought_trigger_query_skipped",
                {
                    "collection": "thought_triggers",
                    "user_id": user_id,
                    "message": message,
                    "reason": "debug_disabled",
                },
            )
            return None

        collection = self._get_legacy_thought_triggers(create=False)
        if collection is None:
            log_trace(
                vector_trace_logger,
                "legacy_thought_trigger_query_skipped",
                {
                    "collection": "thought_triggers",
                    "user_id": user_id,
                    "message": message,
                    "reason": "collection_unavailable",
                },
            )
            return None

        where_clause = {
            "$or": [{"is_dynamic": {"$ne": "true"}}, {"user_id": {"$eq": user_id}}]
        }

        try:
            results = collection.query(
                n_results=n_results,
                where=where_clause,
                **self._query_kwargs(message),
            )
        except Exception as exc:
            logger.warning("Legacy thought trigger query failed: %s", exc)
            log_trace(
                vector_trace_logger,
                "legacy_thought_trigger_query_failed",
                {
                    "collection": "thought_triggers",
                    "user_id": user_id,
                    "message": message,
                    "n_results": n_results,
                    "where_clause": where_clause,
                    "error": str(exc),
                },
            )
            return None
        log_trace(
            vector_trace_logger,
            "legacy_thought_trigger_query",
            {
                "collection": "thought_triggers",
                "user_id": user_id,
                "message": message,
                "n_results": n_results,
                "where_clause": where_clause,
                "used_embeddings": bool(self.embed_fn),
                "ids": results.get("ids", [[]])[0] if results else [],
                "documents": results.get("documents", [[]])[0] if results else [],
                "metadatas": results.get("metadatas", [[]])[0] if results else [],
                "distances": results.get("distances", [[]])[0] if results else [],
            },
        )

        return self._first_result(results)

    def query_user_thought_triggers(
        self,
        message: str,
        user_id: str,
        candidate_user_thought_ids: list[str],
        n_results: int = 1,
    ) -> dict | None:
        candidate_ids = list(dict.fromkeys(candidate_user_thought_ids))
        if not candidate_ids:
            log_trace(
                vector_trace_logger,
                "user_thought_trigger_query_skipped",
                {
                    "collection": "user_thought_triggers",
                    "user_id": user_id,
                    "message": message,
                    "reason": "no_candidate_ids",
                },
            )
            return None

        result = None
        query_mode = "collection_query"
        where_clause = {
            "$and": [
                {"user_id": {"$eq": user_id}},
                {"user_thought_id": {"$in": candidate_ids}},
            ]
        }

        try:
            if self.embed_fn and self.user_thought_embedding_available:
                results = self.user_thought_triggers.query(
                    n_results=min(n_results, len(candidate_ids)),
                    where=where_clause,
                    **self._query_kwargs(message),
                )
                result = self._first_result(results)
            else:
                query_mode = "candidate_rerank_fallback"
                result = self._rerank_candidate_user_thoughts(message, candidate_ids)
        except Exception as exc:
            query_mode = "candidate_rerank_fallback"
            self.user_thought_embedding_available = False
            logger.warning(
                "Falling back to local rerank for user thought query: %s", exc
            )
            result = self._rerank_candidate_user_thoughts(message, candidate_ids)

        log_trace(
            vector_trace_logger,
            "user_thought_trigger_query",
            {
                "collection": "user_thought_triggers",
                "user_id": user_id,
                "message": message,
                "n_results": n_results,
                "query_mode": query_mode,
                "candidate_user_thought_ids": candidate_ids,
                "used_embeddings": bool(self.embed_fn),
                "result_id": result["id"] if result else None,
                "result_metadata": result["metadata"] if result else None,
                "result_score": result["score"] if result else None,
            },
        )
        return result

    def sync_user_thought_triggers(
        self, user_id: str, thoughts: list[dict[str, Any]]
    ) -> None:
        desired_ids: set[str] = set()

        for thought in thoughts:
            user_thought_id = thought.get("user_thought_id")
            if not user_thought_id:
                continue

            state = self._normalize_state(thought.get("state"))
            is_activatable = state == "internalized"
            if not is_activatable:
                continue

            desired_ids.add(user_thought_id)
            semantic_text_version = (
                thought.get("semantic_text_version") or SEMANTIC_TEXT_VERSION
            )
            semantic_text = build_thought_semantic_text(
                thought.get("name", ""),
                thought.get("problem", ""),
                thought.get("trigger_semantics", []),
            )
            metadata = {
                "user_id": user_id,
                "user_thought_id": user_thought_id,
                "thought_definition_id": thought.get("thought_definition_id", ""),
                "source_type": thought.get("source_type", ""),
                # Runtime truth remains in SQLite; these are routing cache hints only.
                "state": state,
                "is_activatable": "true",
                "semantic_text_version": semantic_text_version,
            }
            self._upsert_entry(
                self.user_thought_triggers,
                entry_id=user_thought_id,
                document=semantic_text,
                metadata=metadata,
            )

        existing = self.user_thought_triggers.get(where={"user_id": user_id})
        existing_ids = set(existing.get("ids", [])) if existing else set()
        stale_ids = sorted(existing_ids - desired_ids)
        if stale_ids:
            self.user_thought_triggers.delete(ids=stale_ids)

        log_trace(
            vector_trace_logger,
            "user_thought_trigger_index_sync",
            {
                "collection": "user_thought_triggers",
                "user_id": user_id,
                "desired_ids": sorted(desired_ids),
                "stale_ids": stale_ids,
                "indexed_count": len(desired_ids),
            },
        )

    def _rerank_candidate_user_thoughts(
        self, message: str, candidate_user_thought_ids: list[str]
    ) -> dict | None:
        include_fields = ["documents", "metadatas"]
        if self.embed_fn:
            include_fields.append("embeddings")

        results = self.user_thought_triggers.get(
            ids=candidate_user_thought_ids,
            include=include_fields,
        )
        ids = results.get("ids", []) if results else []
        if not ids:
            return None

        documents = results.get("documents") if results else None
        metadatas = results.get("metadatas") if results else None
        embeddings = results.get("embeddings") if results else None
        documents = documents if documents is not None else []
        metadatas = metadatas if metadatas is not None else []
        embeddings = embeddings if embeddings is not None else []

        query_embedding = None
        if self.embed_fn and self.user_thought_embedding_available:
            try:
                query_embedding = self.embed_fn.embed_query(message)
            except Exception as exc:
                self.user_thought_embedding_available = False
                logger.warning(
                    "User thought rerank falling back to lexical scoring: %s", exc
                )
        ranked: list[dict[str, Any]] = []
        for idx, thought_id in enumerate(ids):
            document = documents[idx] if idx < len(documents) else ""
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            embedding = embeddings[idx] if idx < len(embeddings) else None
            if query_embedding is not None and embedding is not None:
                score = self._cosine_similarity(query_embedding, embedding)
            else:
                score = self._lexical_overlap_score(message, document)
            ranked.append(
                {
                    "id": thought_id,
                    "document": document,
                    "metadata": metadata,
                    "score": score,
                }
            )

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[0] if ranked else None

    def add_dynamic_thought(self, user_id: str, thought_obj: Any):
        """
        将新生成的动态思维持久化到向量库。
        """
        import json
        from enum import Enum

        raw_meta = thought_obj.model_dump()
        clean_meta = {}
        for k, v in raw_meta.items():
            if isinstance(v, (dict, list)):
                clean_meta[k] = json.dumps(v, ensure_ascii=False)
            elif v is None:
                clean_meta[k] = ""
            else:
                clean_meta[k] = str(v.value) if isinstance(v, Enum) else v

        clean_meta["user_id"] = user_id
        clean_meta["is_dynamic"] = "true"

        legacy_collection = self._get_legacy_thought_triggers(create=True)
        if legacy_collection is None:
            logger.warning(
                "Legacy thought trigger collection unavailable; skipping compatibility sync for dynamic thought: %s",
                thought_obj.name,
            )
            return

        legacy_collection.add(
            ids=[thought_obj.id],
            documents=[thought_obj.problem],
            metadatas=[clean_meta],
        )
        logger.info(f"Dynamic thought stored in vector DB: {thought_obj.name}")

    def add_memory(
        self,
        user_id: str,
        content: str,
        entities: list[str],
        emotion: str = "unknown",
        significance: float = 0.5,
        session_id: str | None = None,
    ) -> str:
        """Store a conversation fragment as a vector memory."""
        memory_id = str(uuid.uuid4())
        metadata = {
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "entities": "|".join(entities),
            "emotion": emotion,
            "significance": significance,
            "session_id": session_id or "default",
        }

        self.collection.add(
            ids=[memory_id],
            documents=[content],
            metadatas=[metadata],
        )
        logger.info(
            f"Memory stored: {memory_id} | entities={entities} | significance={significance:.2f}"
        )
        return memory_id

    def recall(self, query: str, user_id: str, limit: int = 5) -> list[dict[str, Any]]:
        """Semantic search for memories relevant to the query."""
        if self.collection.count() == 0:
            return []

        if self.embed_fn:
            raw_vec = self.embed_fn.embed_query(query)
            kwargs = {"query_embeddings": [raw_vec]}
        else:
            kwargs = {"query_texts": [query]}

        results = self.collection.query(
            n_results=min(limit, self.collection.count()),
            where={"user_id": user_id},
            **kwargs,
        )
        log_trace(
            vector_trace_logger,
            "memory_recall_query",
            {
                "collection": "inland_empire_memories",
                "user_id": user_id,
                "query": query,
                "limit": limit,
                "used_embeddings": bool(self.embed_fn),
                "documents": results.get("documents", [[]])[0] if results else [],
                "metadatas": results.get("metadatas", [[]])[0] if results else [],
                "distances": results.get("distances", [[]])[0] if results else [],
            },
        )

        memories = []
        if results and results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 1.0
                memories.append(
                    {
                        "content": doc,
                        "relevance": round(float(1.0 - distance), 3),
                        "entities": meta.get("entities", "").split("|"),
                        "emotion": meta.get("emotion", "unknown"),
                        "significance": meta.get("significance", 0.5),
                        "timestamp": meta.get("timestamp", ""),
                    }
                )

        return memories

    def get_timeline(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve memories in chronological order."""
        if self.collection.count() == 0:
            return []

        results = self.collection.get(
            where={"user_id": user_id},
            limit=limit,
        )

        entries = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"]):
                meta = results["metadatas"][i] if results["metadatas"] else {}
                entries.append(
                    {
                        "content": doc,
                        "entities": meta.get("entities", "").split("|"),
                        "emotion": meta.get("emotion", "unknown"),
                        "timestamp": meta.get("timestamp", ""),
                    }
                )

        entries.sort(key=lambda x: x["timestamp"])
        return entries

    def count(self) -> int:
        return self.collection.count()

    def _get_legacy_thought_triggers(self, *, create: bool) -> Any | None:
        if self.thought_triggers is not None:
            return self.thought_triggers

        try:
            if create:
                self.thought_triggers = self.client.get_or_create_collection(
                    name="thought_triggers",
                    embedding_function=self.embed_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            else:
                self.thought_triggers = self.client.get_collection(
                    name="thought_triggers"
                )
        except Exception as exc:
            logger.warning("Legacy thought_triggers collection init warning: %s", exc)
            return None

        return self.thought_triggers

    def _query_kwargs(self, message: str) -> dict[str, list[Any]]:
        if self.embed_fn:
            raw_vec = self.embed_fn.embed_query(message)
            return {"query_embeddings": [raw_vec]}
        return {"query_texts": [message]}

    def _first_result(self, results: dict[str, Any] | None) -> dict[str, Any] | None:
        if not results:
            return None
        if not results.get("documents") or not results["documents"][0]:
            return None
        return {
            "id": results["ids"][0][0],
            "document": results["documents"][0][0],
            "metadata": results["metadatas"][0][0],
            "score": 1 - results["distances"][0][0],
        }

    def _upsert_entry(
        self,
        collection: Any,
        *,
        entry_id: str,
        document: str,
        metadata: dict[str, Any],
    ) -> None:
        try:
            collection.upsert(
                ids=[entry_id],
                documents=[document],
                metadatas=[metadata],
            )
            return
        except Exception:
            pass

        existing = collection.get(ids=[entry_id])
        if existing and existing.get("ids"):
            collection.update(
                ids=[entry_id],
                documents=[document],
                metadatas=[metadata],
            )
        else:
            collection.add(
                ids=[entry_id],
                documents=[document],
                metadatas=[metadata],
            )

    def _normalize_state(self, state: Any) -> str:
        if hasattr(state, "value"):
            state = state.value
        text = str(state or "discovered").strip()
        if "." in text:
            text = text.split(".")[-1]
        return text.lower() or "discovered"

    def _lexical_overlap_score(self, query: str, document: str) -> float:
        query_tokens = self._semantic_tokens(query)
        document_tokens = self._semantic_tokens(document)
        if not query_tokens or not document_tokens:
            return 0.0
        overlap = query_tokens & document_tokens
        union = query_tokens | document_tokens
        if not union:
            return 0.0
        return len(overlap) / len(union)

    def _semantic_tokens(self, text: str) -> set[str]:
        compact = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text))
        tokens = {token for token in compact.split() if token}
        chars = {ch for ch in compact.replace(" ", "") if ch}
        if tokens or chars:
            return tokens | chars
        return {ch for ch in str(text) if not ch.isspace()}

    def _cosine_similarity(
        self,
        left: list[float] | tuple[float, ...],
        right: list[float] | tuple[float, ...],
    ) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        numerator = sum(float(a) * float(b) for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(float(a) * float(a) for a in left))
        right_norm = math.sqrt(sum(float(b) * float(b) for b in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)
