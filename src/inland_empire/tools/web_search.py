"""Provider-configurable web search tool (OpenRouter by default)."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from inland_empire.config import (
    llm_http_timeout_seconds,
    openrouter_web_engine,
    web_search_provider,
)
from inland_empire.llm import transport
from inland_empire.llm.providers import chat as chat_provider
from inland_empire.logic.grounding import (
    format_grounding_context,
    rerank_results_with_trust,
)
from inland_empire.observability.trace_logging import log_trace, vector_trace_logger
from inland_empire.tools.base import Evidence, ToolResult

logger = logging.getLogger(__name__)


def _decode_duckduckgo_href(raw_href: str) -> str:
    if not raw_href:
        return ""
    if raw_href.startswith("//duckduckgo.com/l/?"):
        raw_href = raw_href.replace("//duckduckgo.com", "", 1)
    if raw_href.startswith("http://") or raw_href.startswith("https://"):
        return raw_href
    if raw_href.startswith("/l/?"):
        query = urlparse(raw_href).query
        params = parse_qs(query)
        uddg = params.get("uddg", [""])[0]
        if uddg:
            return unquote(uddg)
    return ""


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
    reraise=True,
)
def _web_search_duckduckgo(query: str, limit: int = 5) -> list[dict[str, str]]:
    """
    Lightweight web search grounding via DuckDuckGo HTML results.
    Returns title/url/snippet list.
    """
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    resp = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (compatible; InlandEmpire/1.0)"},
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Search error {resp.status_code}: {resp.text[:200]}")

    html = resp.text
    raw_results: list[dict[str, str]] = []

    for match in re.finditer(
        r'(?s)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        html,
    ):
        raw_href = match.group(1)
        title_html = match.group(2)
        title = re.sub(r"<.*?>", "", title_html).strip()
        link = _decode_duckduckgo_href(raw_href)
        if not link:
            continue

        tail = html[match.end() : match.end() + 1200]
        snippet_match = re.search(
            r'(?s)<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            tail,
        )
        if not snippet_match:
            snippet_match = re.search(
                r'(?s)<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
                tail,
            )
        snippet = (
            re.sub(r"<.*?>", "", snippet_match.group(1)).strip()
            if snippet_match
            else ""
        )

        raw_results.append({"title": title, "url": link, "snippet": snippet})
        if len(raw_results) >= max(limit * 3, 12):
            break

    reranked = rerank_results_with_trust(raw_results, query, limit)
    log_trace(
        vector_trace_logger,
        "web_search_grounding",
        {
            "query": query,
            "limit": limit,
            "raw_results": raw_results,
            "reranked_results": reranked,
        },
    )
    return reranked


async def asearch_web_queries(
    queries: list[str],
    *,
    limit_per_query: int = 5,
    final_limit: int = 8,
) -> dict[str, Any]:
    deduped_queries: list[str] = []
    for query in queries:
        cleaned = (query or "").strip()
        if cleaned and cleaned not in deduped_queries:
            deduped_queries.append(cleaned)

    provider = web_search_provider()
    merged: list[dict[str, str]] = []
    for query in deduped_queries[:4]:
        try:
            if provider == "openrouter":
                results = await _web_search_openrouter(query, limit_per_query)
            elif provider == "duckduckgo":
                results = await asyncio.to_thread(
                    _web_search_duckduckgo, query, limit_per_query
                )
            else:
                raise ValueError(f"Unsupported WEB_SEARCH_PROVIDER: {provider}")
        except Exception as e:
            logger.warning("Search request failed for query '%s': %s", query, e)
            results = []
        for item in results:
            enriched = dict(item)
            enriched.setdefault("matched_query", query)
            merged.append(enriched)

    all_reranked = rerank_results_with_trust(
        merged,
        " ".join(deduped_queries),
        max(final_limit, len(merged)),
    )
    reranked = all_reranked[:final_limit]
    log_trace(
        vector_trace_logger,
        "multi_query_grounding",
        {
            "queries": deduped_queries,
            "limit_per_query": limit_per_query,
            "final_limit": final_limit,
            "merged_results": merged,
            "all_reranked_results": all_reranked,
            "reranked_results": reranked,
        },
    )
    return {
        "queries": deduped_queries,
        "provider": provider,
        "results": reranked,
        "all_results": all_reranked,
        "grounding": format_grounding_context(" | ".join(deduped_queries), reranked),
    }


async def _web_search_openrouter(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Search through OpenRouter's server-side web tool and normalize citations."""
    payload = {
        "model": chat_provider.fast_chat_model(),
        "messages": [
            {
                "role": "user",
                "content": (
                    "Search the web for the following query. Use the web search tool "
                    "and briefly summarize only what the cited sources support.\n\n"
                    f"Query: {query}"
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "engine": openrouter_web_engine(),
                    "max_results": limit,
                    "max_total_results": limit,
                    "max_characters": 2000,
                },
            }
        ],
    }
    async with httpx.AsyncClient(timeout=llm_http_timeout_seconds()) as client:
        response = await client.post(
            chat_provider.chat_url(),
            json=payload,
            headers=chat_provider.auth_headers(),
        )
    if response.status_code >= 400:
        raise RuntimeError(
            f"OpenRouter search error {response.status_code}: {response.text[:200]}"
        )
    data = response.json()
    message = transport._extract_choice_message(data)
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for annotation in message.get("annotations") or []:
        if annotation.get("type") != "url_citation":
            continue
        citation = annotation.get("url_citation") or {}
        url = str(citation.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "title": str(citation.get("title") or url),
                "url": url,
                "snippet": str(citation.get("content") or "").strip(),
            }
        )
    if not results:
        raise RuntimeError("OpenRouter web search returned no URL citations")
    return rerank_results_with_trust(results, query, limit)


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
