import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import Any

from inland_empire.settings import USER_GRAPH_JSON

logger = logging.getLogger("InlandEmpire.Memory.Graph")


class MemoryGraph:
    """
    Lightweight relationship graph tracking Entity → Emotion → Theme connections.
    Persisted as JSON for simplicity.
    """

    def __init__(self, persist_path: str | None = None):
        if persist_path is None:
            persist_path = str(USER_GRAPH_JSON)

        self.persist_path = persist_path
        # Structure: { entity: { "emotions": {emotion: count}, "themes": {theme: count}, "last_seen": iso_str } }
        self.graph: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, encoding="utf-8") as f:
                    self.graph = json.load(f)
                logger.info(f"Memory graph loaded: {len(self.graph)} entities")
            except (OSError, json.JSONDecodeError) as e:
                logger.warning(f"Failed to load memory graph: {e}, starting fresh")
                self.graph = {}
        else:
            self.graph = {}

    def save(self):
        os.makedirs(os.path.dirname(self.persist_path), exist_ok=True)
        with open(self.persist_path, "w", encoding="utf-8") as f:
            json.dump(self.graph, f, ensure_ascii=False, indent=2)

    def add_connection(self, entity: str, emotion: str, theme: str = ""):
        """Record an entity-emotion-theme observation."""
        entity_lower = entity.lower()

        if entity_lower not in self.graph:
            self.graph[entity_lower] = {
                "display_name": entity,
                "emotions": defaultdict(int),
                "themes": defaultdict(int),
                "mention_count": 0,
                "first_seen": datetime.now().isoformat(),
                "last_seen": datetime.now().isoformat(),
            }

        node = self.graph[entity_lower]
        node["mention_count"] = node.get("mention_count", 0) + 1
        node["last_seen"] = datetime.now().isoformat()

        # Handle defaultdict serialization
        if not isinstance(node["emotions"], defaultdict):
            node["emotions"] = defaultdict(int, node["emotions"])
        if not isinstance(node["themes"], defaultdict):
            node["themes"] = defaultdict(int, node["themes"])

        if emotion:
            node["emotions"][emotion] += 1
        if theme:
            node["themes"][theme] += 1

        self.save()

    def get_entity_profile(self, entity: str) -> dict[str, Any] | None:
        """Get the full emotional profile of an entity."""
        node = self.graph.get(entity.lower())
        if not node:
            return None

        return {
            "entity": node.get("display_name", entity),
            "mention_count": node.get("mention_count", 0),
            "emotions": dict(node.get("emotions", {})),
            "themes": dict(node.get("themes", {})),
            "first_seen": node.get("first_seen", ""),
            "last_seen": node.get("last_seen", ""),
        }

    def get_recurring_patterns(self, min_mentions: int = 2) -> list[dict[str, Any]]:
        """Find entities that appear frequently — 'load-bearing' memories."""
        patterns = []
        for key, node in self.graph.items():
            count = node.get("mention_count", 0)
            if count >= min_mentions:
                dominant_emotion = ""
                emotions = node.get("emotions", {})
                if emotions:
                    dominant_emotion = max(emotions, key=lambda e: emotions[e])

                patterns.append(
                    {
                        "entity": node.get("display_name", key),
                        "mentions": count,
                        "dominant_emotion": dominant_emotion,
                        "themes": list(node.get("themes", {}).keys()),
                    }
                )

        patterns.sort(key=lambda p: p["mentions"], reverse=True)
        return patterns

    def get_all_entities(self) -> list[str]:
        return [v.get("display_name", k) for k, v in self.graph.items()]

    def summary_for_prompt(self) -> str:
        """Generate a concise summary of the memory graph for inclusion in LLM context."""
        patterns = self.get_recurring_patterns(min_mentions=1)
        if not patterns:
            return ""

        lines = []
        for p in patterns[:10]:  # Top 10 entities
            emotion_str = (
                f" (dominant emotion: {p['dominant_emotion']})"
                if p["dominant_emotion"]
                else ""
            )
            theme_str = (
                f" [themes: {', '.join(p['themes'][:3])}]" if p["themes"] else ""
            )
            lines.append(
                f"- {p['entity']}: mentioned {p['mentions']}x{emotion_str}{theme_str}"
            )

        return "User's Key Memory Entities:\n" + "\n".join(lines)
