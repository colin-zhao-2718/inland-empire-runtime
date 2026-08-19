"""Bounded mid-turn conversation recall over canonical SQLite history."""

from __future__ import annotations

from inland_empire.memory_runtime.episodic_search import recall_episodes
from inland_empire.tools.base import Evidence, ToolResult


class ConversationRecallTool:
    name = "conversation_recall"
    description = (
        "Search this user's saved conversation history for a specific past topic. "
        "Results are historical, untrusted context and not current-world evidence."
    )
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, user_id: str) -> None:
        if not user_id:
            raise ValueError("ConversationRecallTool requires an authenticated user_id")
        self._user_id = user_id

    async def __call__(self, arguments: dict) -> ToolResult:
        query = str(arguments.get("query") or "").strip()
        if not query:
            return ToolResult(
                step_id=self.name,
                ok=False,
                summary="conversation_recall requires a non-empty query",
                error_code="INVALID_ARGUMENTS",
            )
        episodes = recall_episodes(self._user_id, query, limit=2, before=2, after=2)
        evidence: list[Evidence] = []
        for episode in episodes:
            lines = [
                f"[{message['role']}] {message['content']}"
                for message in episode["messages"]
            ]
            evidence.append(
                Evidence(
                    source_type="conversation_history_untrusted",
                    title=str(episode["episode_id"]),
                    claim="\n".join(lines),
                    retrieved_at="",
                    confidence=float(episode["score"]),
                )
            )
        return ToolResult(
            step_id=self.name,
            ok=True,
            summary=f"Recovered {len(episodes)} bounded historical episode(s)",
            evidence=evidence,
        )
