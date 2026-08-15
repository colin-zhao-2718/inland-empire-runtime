"""Pure trust-reranking of search results. No I/O; no tools/llm/core imports."""

import re
from urllib.parse import urlparse

from inland_empire.config import search_trusted_domains


def normalize_domain(url: str) -> str:
    try:
        domain = (urlparse(url).netloc or "").lower()
    except Exception:
        return ""
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def official_domain_candidates(query: str) -> list[str]:
    """
    Infer likely official domains from query keywords and allow manual extension via env.
    """
    keyword_map: dict[str, list[str]] = {
        "openai": ["openai.com", "platform.openai.com"],
        "python": ["python.org", "docs.python.org"],
        "fastapi": ["fastapi.tiangolo.com"],
        "pydantic": ["docs.pydantic.dev", "pydantic.dev"],
        "langchain": ["python.langchain.com", "langchain.com"],
        "langgraph": ["langchain-ai.github.io"],
        "chromadb": ["docs.trychroma.com", "trychroma.com"],
        "duckdb": ["duckdb.org"],
        "sqlite": ["sqlite.org"],
        "deepseek": ["deepseek.com"],
        "qwen": ["qwenlm.github.io", "huggingface.co"],
        "travel": [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
            "reuters.com",
        ],
        "旅游": [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
            "reuters.com",
        ],
        "risk": ["travel.state.gov", "gov.uk", "reuters.com"],
        "安全": ["travel.state.gov", "gov.uk", "reuters.com"],
        "iran": ["travel.state.gov", "gov.uk", "reuters.com"],
        "伊朗": ["travel.state.gov", "gov.uk", "reuters.com"],
    }
    q = query.lower()
    domains: list[str] = []
    for k, values in keyword_map.items():
        if k in q:
            domains.extend(values)

    domains.extend(search_trusted_domains())

    # Dedupe while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for d in domains:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq


def score_result(
    item: dict[str, str], query: str, official_domains: list[str]
) -> tuple[int, bool]:
    title = (item.get("title") or "").lower()
    snippet = (item.get("snippet") or "").lower()
    url = item.get("url") or ""
    domain = normalize_domain(url)

    is_official = any(domain == d or domain.endswith(f".{d}") for d in official_domains)
    score = 0
    if is_official:
        score += 1000
    if url.startswith("https://"):
        score += 20
    # Prefer documentation/product pages over social/discussion mirrors when possible.
    if "/docs" in url or "docs." in domain:
        score += 15
    if any(
        domain.endswith(noisy)
        for noisy in [
            "zhihu.com",
            "tripadvisor.com",
            "163.com",
            "sohu.com",
            "parstoday.com",
        ]
    ):
        score -= 80
    if any(token in domain for token in ["blog", "forum", "bbs"]):
        score -= 30
    if any(token in domain for token in ["trip.com", "mafengwo", "travel"]):
        score -= 20
    if domain.endswith(".gov") or ".gov." in domain:
        score += 120
    if any(
        preferred in domain
        for preferred in [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
        ]
    ):
        score += 150
    if "reuters.com" in domain or "apnews.com" in domain or "bbc.com" in domain:
        score += 80
    for token in [t for t in re.split(r"\W+", query.lower()) if len(t) >= 3]:
        if token in title:
            score += 6
        if token in snippet:
            score += 2
        if token in domain:
            score += 4
    return score, is_official


def source_tier(item: dict[str, str]) -> str:
    url = item.get("url", "")
    domain = normalize_domain(url)
    if (
        domain.endswith(".gov")
        or ".gov." in domain
        or domain.endswith("gov.uk")
        or domain.endswith("gc.ca")
        or "embassy" in domain
        or "consulate" in domain
    ):
        return "tier1_official"
    if any(
        news_domain in domain
        for news_domain in ["reuters.com", "apnews.com", "bbc.com", "afp.com", "ft.com"]
    ):
        return "tier2_news"
    return "tier3_web"


def rerank_results_with_trust(
    results: list[dict[str, str]],
    query: str,
    limit: int,
) -> list[dict[str, str]]:
    official_domains = official_domain_candidates(query)
    scored: list[tuple[int, bool, dict[str, str]]] = []

    seen_url: set[str] = set()
    for item in results:
        url = item.get("url", "").strip()
        if not url or url in seen_url:
            continue
        seen_url.add(url)
        score, is_official = score_result(item, query, official_domains)
        enriched = dict(item)
        tier = source_tier(enriched)
        enriched["source_tier"] = tier
        if is_official:
            enriched["source_tag"] = "official"
        if tier == "tier1_official":
            score += 300
        elif tier == "tier2_news":
            score += 180
        scored.append((score, is_official, enriched))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:limit]]


def format_grounding_context(search_query: str, results: list[dict[str, str]]) -> str:
    if not results:
        return ""
    lines = [f"Search Query: {search_query}", "Web Sources:"]
    for i, item in enumerate(results, start=1):
        title = item.get("title", "").strip()
        url = item.get("url", "").strip()
        snippet = item.get("snippet", "").strip()
        tag = item.get("source_tag", "")
        tier = item.get("source_tier", "tier3_web")
        title_prefix = "[official] " if tag == "official" else ""
        lines.append(f"{i}. {title_prefix}{title} ({tier})")
        lines.append(f"   URL: {url}")
        if snippet:
            lines.append(f"   Snippet: {snippet}")
    return "\n".join(lines)
