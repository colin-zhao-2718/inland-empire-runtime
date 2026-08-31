"""Default framework-neutral tool registry construction."""

from inland_empire.tools.conversation_recall import ConversationRecallTool
from inland_empire.tools.memory import RetrieveMemoryTool
from inland_empire.tools.registry import ToolRegistry
from inland_empire.tools.web_search import WebSearchTool


def build_default_tool_registry(user_id: str) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(WebSearchTool())
    registry.register(RetrieveMemoryTool(user_id=user_id))
    registry.register(ConversationRecallTool(user_id=user_id))
    return registry
