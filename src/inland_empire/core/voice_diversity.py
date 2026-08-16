"""Sibling voice diversity utilities.

Embedding-backed pairwise similarity between this turn's skill voices. The
cognition node uses these to detect near-duplicate ``voice_line`` outputs and
trigger a local retry on the conflicting (later) voice only, so the pipeline
never rewrites the whole roster when one voice drifts into another's territory.

The check degrades gracefully: when the embedding provider is unavailable the
helpers return "no conflict" and the pipeline proceeds unchanged.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from inland_empire.llm.local_embedding import get_local_embedding_function

logger = logging.getLogger(__name__)

# Pairwise cosine similarity above this means "too similar for one turn".
# Tuned from a real run: a visibly duplicated Logic/Inland Empire pair scored
# ~0.69 on the configured embedding model while well-differentiated voices
# landed around 0.64, so the boundary sits near 0.68. Overridable via the
# SIBLING_SIMILARITY_THRESHOLD env var for eval runs.
DEFAULT_SIBLING_SIMILARITY_THRESHOLD = 0.68
SIBLING_SIMILARITY_THRESHOLD = DEFAULT_SIBLING_SIMILARITY_THRESHOLD

EmbedFn = Callable[[str], list[float]]


def sibling_similarity_threshold() -> float:
    """Resolve the pairwise-conflict threshold, honouring the env override."""
    raw = os.getenv("SIBLING_SIMILARITY_THRESHOLD", "").strip()
    try:
        value = float(raw)
    except ValueError:
        value = DEFAULT_SIBLING_SIMILARITY_THRESHOLD
    return max(0.0, min(1.0, value))

# Default-path embedding cache: the sibling gate and the metrics recorder both
# embed this turn's voice lines; caching avoids paying twice. Explicitly passed
# embed functions (tests) bypass the cache.
_embedding_cache: dict[str, tuple[float, ...]] = {}


def clear_embedding_cache() -> None:
    """Drop cached embeddings (used by tests and long-running processes)."""
    _embedding_cache.clear()


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors (0.0 on mismatch)."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def embed_texts(
    texts: list[str], embed_fn: EmbedFn | None = None
) -> list[list[float]] | None:
    """Embed each text, returning ``None`` when the check cannot run."""
    use_cache = embed_fn is None
    if embed_fn is None:
        try:
            embed_fn = get_local_embedding_function().embed_query
        except Exception as exc:
            logger.warning(
                "Sibling similarity embedding unavailable; skipping check: %s", exc
            )
            return None
    vectors: list[list[float]] = []
    try:
        for text in texts:
            if not text or not text.strip():
                return None
            key = text.strip()
            if use_cache and key in _embedding_cache:
                vectors.append(list(_embedding_cache[key]))
                continue
            vec = [float(x) for x in embed_fn(key)]
            if use_cache:
                _embedding_cache[key] = tuple(vec)
            vectors.append(vec)
    except Exception as exc:
        logger.warning("Sibling similarity embedding failed; skipping check: %s", exc)
        return None
    return vectors


def pairwise_conflicts(
    texts: list[str],
    threshold: float | None = None,
    embed_fn: EmbedFn | None = None,
) -> list[tuple[int, int, float]]:
    """Return ``(i, j, similarity)`` for pairs whose similarity >= threshold.

    ``j > i``; callers retry the later voice (the one generated second).
    """
    if threshold is None:
        threshold = sibling_similarity_threshold()
    vectors = embed_texts(texts, embed_fn=embed_fn)
    if vectors is None or len(vectors) < 2:
        return []
    conflicts: list[tuple[int, int, float]] = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sim = cosine_similarity(vectors[i], vectors[j])
            if sim >= threshold:
                conflicts.append((i, j, sim))
    return conflicts


def max_pairwise_similarity(
    texts: list[str], embed_fn: EmbedFn | None = None
) -> float:
    """Max pairwise cosine similarity; 0.0 when the check cannot run."""
    vectors = embed_texts(texts, embed_fn=embed_fn)
    if vectors is None or len(vectors) < 2:
        return 0.0
    best = 0.0
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            best = max(best, cosine_similarity(vectors[i], vectors[j]))
    return best
