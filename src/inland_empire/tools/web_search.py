"""Provider-configurable web search tool (OpenRouter by default)."""

from __future__ import annotations

from datetime import datetime, timezone

from inland_empire.llm.client import asearch_web_queries
from inland_empire.tools.base import Evidence, ToolResult


class WebSearchTool:
    """Search the web for current facts and background information."""

    name = "search_web"
    description = "Search the web for current facts, news, and background information."
    input_schema = {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Search queries to run (max 3)",
                "maxItems": 3,
            },
        },
        "required": ["queries"],
    }

    async def __call__(self, arguments: dict) -> ToolResult:
        queries = arguments.get("queries", [])[:3]
        if not queries:
            return ToolResult(
                step_id="search_web",
                ok=False,
                summary="No search queries provided",
                error_code="INVALID_ARGUMENTS",
            )
        try:
            result = await asearch_web_queries(queries, limit_per_query=3, final_limit=5)
        except Exception as exc:
            return ToolResult(
                step_id="search_web",
                ok=False,
                summary=f"Search failed: {exc}",
                retryable=True,
                error_code="SEARCH_ERROR",
            )

        sources = result.get("results", [])
        usable_sources = [
            item for item in sources if str(item.get("snippet") or "").strip()
        ]
        evidence = [
            Evidence(
                source_type=item.get("source_tier", "tier3_web"),
                title=item.get("title", ""),
                url=item.get("url"),
                claim=str(item.get("snippet") or "").strip(),
                retrieved_at=datetime.now(timezone.utc).isoformat(),
            )
            for item in usable_sources
        ]
        return ToolResult(
            step_id="search_web",
            ok=True,
            summary=(
                f"Found {len(usable_sources)} usable results "
                f"from {len(sources)} candidates for {len(queries)} queries"
            ),
            evidence=evidence,
        )
