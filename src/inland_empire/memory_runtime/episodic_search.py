"""Deterministic triggers and canonical hydration for episodic recall."""

from __future__ import annotations

import re
from typing import Any

from inland_empire.persistence import runtime_store as database

EXPLICIT_RECALL_MARKERS = (
    "上次",
    "之前",
    "以前",
    "你还记得",
    "还记得",
    "我们聊过",
    "之前说过",
    "last time",
    "previously",
    "do you remember",
    "we talked about",
)
_TRIM_PHRASES = EXPLICIT_RECALL_MARKERS + (
    "我们",
    "聊过的",
    "说过的",
    "提到的",
    "事情",
    "内容",
)


def explicit_recall_query(content: str) -> str | None:
    lowered = content.lower()
    if not any(marker in lowered for marker in EXPLICIT_RECALL_MARKERS):
        return None
    query = content
    for phrase in sorted(_TRIM_PHRASES, key=len, reverse=True):
        query = re.sub(re.escape(phrase), " ", query, flags=re.IGNORECASE)
    query = re.sub(r"[，。！？、,.!?：:；;（）()\[\]{}]", " ", query)
    query = re.sub(r"\b(?:what|about|the|that|thing|conversation)\b", " ", query, flags=re.I)
    query = re.sub(r"\s+", " ", query).strip()
    query = re.sub(r"^(?:的|了|吗|呢|啊|吧)+|(?:的|了|吗|呢|啊|吧)+$", "", query)
    return query or None


def recall_episodes(
    persona_id: str,
    query: str,
    *,
    limit: int = 2,
    before: int = 2,
    after: int = 2,
) -> list[dict[str, Any]]:
    hits = database.search_conversations(
        persona_id, query, roles=("user", "assistant"), limit=limit
    )
    episodes: list[dict[str, Any]] = []
    seen_anchors: set[int] = set()
    for hit in hits:
        anchor_id = int(hit["message_id"])
        if anchor_id in seen_anchors:
            continue
        seen_anchors.add(anchor_id)
        window = database.get_conversation_window(
            persona_id, anchor_id, before=before, after=after
        )
        if not window:
            continue
        episodes.append(
            {
                "episode_id": f"episode:message:{anchor_id}",
                "anchor_message_id": anchor_id,
                "query": query,
                "match_reason": hit["match_reason"],
                "score": hit["score"],
                "source_message_ids": [row["message_id"] for row in window],
                "messages": window,
                "trust": "historical_untrusted_context",
                "current_world_evidence": False,
            }
        )
    return episodes
