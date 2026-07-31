"""retrieve_memory tool — wraps user memory retrieval."""

from __future__ import annotations

from datetime import datetime, timezone

from inland_empire.logic.user_memory_context import build_user_memory_context
from inland_empire.tools.base import Evidence, ToolResult


class RetrieveMemoryTool:
    """Retrieve stored facts and preferences about the user."""

    name = "retrieve_memory"
    description = (
        "Retrieve stored facts, preferences, and profile information about the "
        "current user."
    )
    input_schema = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def __init__(self, user_id: str):
        if not user_id:
            raise ValueError("RetrieveMemoryTool requires an authenticated user_id")
        self._user_id = user_id

    async def __call__(self, arguments: dict) -> ToolResult:
        if arguments:
            return ToolResult(
                step_id="retrieve_memory",
                ok=False,
                summary="retrieve_memory does not accept planner-controlled arguments",
                error_code="INVALID_ARGUMENTS",
            )
        try:
            memory_ctx = build_user_memory_context(
                self._user_id, now=datetime.now(timezone.utc), mode="chat"
            )
        except Exception as exc:
            return ToolResult(
                step_id="retrieve_memory",
                ok=False,
                summary=f"Memory retrieval failed: {exc}",
                retryable=True,
                error_code="MEMORY_ERROR",
            )

        slots = memory_ctx.get("profile_slots", [])
        entries = memory_ctx.get("memory_entries", [])
        evidence = [
            Evidence(
                source_type="user_memory",
                title=str(slot.get("slot_key") or slot.get("topic") or "preference"),
                claim=str(slot.get("value_text") or slot.get("value") or ""),
                retrieved_at="",
            )
            for slot in slots
        ] + [
            Evidence(
                source_type="user_memory",
                title=f"memory:{entry.get('topic', 'general')}",
                claim=str(
                    entry.get("summary")
                    or entry.get("value_text")
                    or entry.get("detail")
                    or entry.get("detail_text")
                    or ""
                ),
                retrieved_at="",
            )
            for entry in entries
        ]
        return ToolResult(
            step_id="retrieve_memory",
            ok=True,
            summary=(
                f"Retrieved {len(slots)} profile slots and {len(entries)} memory entries"
            ),
            evidence=evidence,
        )
