import logging
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from inland_empire.core.state import AgentState
from inland_empire.llm.structured import agenerate_structured
from inland_empire.persona.skills_library import SKILLS
from inland_empire.prompts.reality import build_background_fetch_prompt
from inland_empire.tools.web_search import asearch_web_queries

logger = logging.getLogger(__name__)

VALID_SKILL_NAMES = {skill.name for skill in SKILLS}
SKILL_ALIAS_MAP = {
    "travel_advisory_parser": "Encyclopedia",
    "geopolitical_risk_assessor": "Logic",
    "safety_guideline_enforcer": "Volition",
    "fear_amplifier": "Half Light",
    "adventure_temptation": "Endurance",
    "cultural_curiosity": "Inland Empire",
    "scene_imagist": "Inland Empire",
    "environment_reader": "Shivers",
}


class BackgroundFetchResult(BaseModel):
    background_summary: str = Field(
        description="一句到两句的现实背景总结，先给判断，再给局势。"
    )
    risk_level: str = Field(
        description="风险等级。可选 low / medium / high / critical / none"
    )
    factual_claims: list[str] = Field(
        description="支撑判断的关键事实列表，3条以内，具体、可验证。"
    )
    uncertainties: list[str] = Field(
        description="仍然存在的不确定性。没有则返回空数组。"
    )
    recommended_anchor_skills: list[str] = Field(
        description="最适合定义现实背景的 anchor skills。"
    )
    suggested_chorus_skills: list[str] = Field(
        description="最适合围绕现实做情绪、恐惧、诱惑、想象反应的 chorus skills。"
    )


def reality_gate_node(state: AgentState) -> dict[str, Any]:
    logger.info(
        "Reality gate: needs_background=%s | background_types=%s | factuality_mode=%s",
        state.get("needs_background", False),
        ", ".join(state.get("background_types", [])) or "none",
        state.get("factuality_mode", "none"),
    )
    return {
        "response_mode": state.get("response_mode", "dramatic"),
        "direct_answer_required": state.get("direct_answer_required", False),
        "disable_lore_context": state.get("disable_lore_context", False),
        "question_signals": list(state.get("question_signals", [])),
        "needs_background": state.get("needs_background", False),
        "background_types": list(state.get("background_types", [])),
        "factuality_mode": state.get("factuality_mode", "none"),
        "time_sensitivity": state.get("time_sensitivity", "low"),
        "recommended_anchor_skills": list(
            state.get("recommended_anchor_skills", [])
        ),
        "suggested_chorus_skills": list(
            state.get("suggested_chorus_skills", [])
        ),
    }


async def background_fetch_node(state: AgentState) -> dict[str, Any]:
    if not state.get("needs_background"):
        logger.info("Background fetch skipped: no reality grounding required.")
        return {
            "background_context": {
                "summary": "",
                "risk_level": "none",
                "factual_claims": [],
                "uncertainties": [],
                "sources": [],
            }
        }

    background_types = state.get("background_types", [])
    sanitized_history = [
        msg for msg in state.get("chat_history", []) if msg.get("role") == "user"
    ]

    queries = _build_background_queries(state["message"], background_types)
    search_pack = await asearch_web_queries(
        queries,
        limit_per_query=5,
        final_limit=8,
    )
    selected_sources = _select_background_sources(
        search_pack.get("all_results", []) or search_pack.get("results", [])
    )
    grounding = _format_background_grounding(
        search_pack.get("queries", []), selected_sources
    )

    prompt = build_background_fetch_prompt(
        background_types=background_types,
        factuality_mode=state.get("factuality_mode", "none"),
        time_sensitivity=state.get("time_sensitivity", "low"),
        grounding=grounding,
    )

    result = await agenerate_structured(
        prompt,
        state["message"],
        BackgroundFetchResult,
        context={
            "response_mode": "grounded",
            "disable_lore_context": True,
            "direct_answer_required": True,
        },
        chat_history=sanitized_history,
    )

    if not isinstance(result, dict):
        result = {}

    background_context = {
        "summary": result.get("background_summary", ""),
        "risk_level": result.get("risk_level", "unknown"),
        "factual_claims": result.get("factual_claims", []),
        "uncertainties": result.get("uncertainties", []),
        "sources": selected_sources,
    }
    recommended_anchor_skills = _dedupe_skills(
        _normalize_skill_names(
            result.get("recommended_anchor_skills", [])
            or state.get("recommended_anchor_skills", [])
        )
    )
    suggested_chorus_skills = _dedupe_skills(
        _normalize_skill_names(
            result.get("suggested_chorus_skills", [])
            or state.get("suggested_chorus_skills", [])
        )
    )

    if not recommended_anchor_skills:
        recommended_anchor_skills = _normalize_skill_names(
            state.get("recommended_anchor_skills", [])
        )
    if not suggested_chorus_skills:
        suggested_chorus_skills = _normalize_skill_names(
            state.get("suggested_chorus_skills", [])
        )

    logger.info(
        "Background fetched: risk=%s | anchors=%s | chorus=%s | sources=%s",
        background_context["risk_level"],
        ", ".join(recommended_anchor_skills) or "none",
        ", ".join(suggested_chorus_skills) or "none",
        ", ".join(
            [
                f"{item.get('source_tier', 'tier3_web')}:{item.get('title', '')[:40]}"
                for item in selected_sources
            ]
        )
        or "none",
    )

    return {
        "background_context": background_context,
        "recommended_anchor_skills": recommended_anchor_skills,
        "suggested_chorus_skills": suggested_chorus_skills,
    }


def _dedupe_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for skill in skills:
        if skill and skill not in seen:
            seen.add(skill)
            ordered.append(skill)
    return ordered


def _normalize_skill_names(skills: list[str]) -> list[str]:
    normalized: list[str] = []
    for skill in skills:
        if not skill:
            continue
        candidate = str(skill).strip()
        if candidate in VALID_SKILL_NAMES:
            normalized.append(candidate)
            continue
        lowered = candidate.lower().replace("-", "_").replace(" ", "_")
        alias = SKILL_ALIAS_MAP.get(lowered)
        if alias:
            normalized.append(alias)
            logger.info(
                "Normalized external skill alias '%s' -> '%s'", candidate, alias
            )
            continue
        for valid_name in VALID_SKILL_NAMES:
            if valid_name.lower() == candidate.lower():
                normalized.append(valid_name)
                break
    return normalized


def _build_background_queries(message: str, background_types: list[str]) -> list[str]:
    subject = _extract_subject_hint(message)
    english_subject = SUBJECT_TRANSLATIONS.get(subject, subject)
    queries = [message]

    if "travel" in background_types or "risk" in background_types:
        if subject:
            queries.extend(
                [
                    f"{subject} 旅行警告 最新",
                    f"{english_subject} travel advisory latest",
                    f"{english_subject} travel.state.gov travel advisory",
                    f"{english_subject} gov.uk travel advice",
                    f"{english_subject} conflict Reuters latest",
                ]
            )
        else:
            queries.extend(
                [
                    f"{message} 官方 旅行警告",
                    f"{message} 官方 使馆",
                    f"{message} Reuters latest",
                ]
            )
    elif "weather" in background_types:
        if subject:
            queries.extend(
                [
                    f"{subject} 天气 预报",
                    f"{english_subject} weather forecast",
                ]
            )
    elif "policy" in background_types or "law" in background_types:
        queries.append(f"{message} 官方")

    return _dedupe_text(queries)


def _extract_subject_hint(message: str) -> str:
    cleaned = (
        (message or "")
        .replace("现在", " ")
        .replace("当前", " ")
        .replace("最近", " ")
        .replace("今日", " ")
        .replace("今天", " ")
        .replace("适合", " ")
        .replace("去", " ")
        .replace("旅游", " ")
        .replace("旅行", " ")
        .replace("安全性", " ")
        .replace("安全吗", " ")
        .replace("合适吗", " ")
        .replace("吗", " ")
        .replace("？", " ")
        .replace("?", " ")
    )
    tokens = [token.strip() for token in cleaned.split() if token.strip()]
    if tokens:
        return tokens[0]
    if "伊朗" in message:
        return "伊朗"
    return ""


def _select_background_sources(results: list[dict[str, str]]) -> list[dict[str, str]]:
    tier1 = _dedupe_sources_by_domain(
        [item for item in results if item.get("source_tier") == "tier1_official"]
    )
    tier2 = _dedupe_sources_by_domain(
        [item for item in results if item.get("source_tier") == "tier2_news"]
    )
    tier3 = _dedupe_sources_by_domain(
        [item for item in results if item.get("source_tier") == "tier3_web"]
    )

    selected: list[dict[str, str]] = []
    selected.extend(tier1[:2])
    if tier2:
        selected.extend(tier2[:2])
    selected = _dedupe_sources_by_url(selected)

    if len(selected) < 5:
        selected.extend(_take_new_sources(tier1[2:], selected, limit=5 - len(selected)))
    if len(selected) < 5:
        selected.extend(_take_new_sources(tier3, selected, limit=5 - len(selected)))
    return selected[:5]


def _format_background_grounding(
    queries: list[str], results: list[dict[str, str]]
) -> str:
    if not results:
        return ""
    lines = [
        "Queries:",
        *[f"- {query}" for query in queries],
        "Sources:",
    ]
    for idx, item in enumerate(results, start=1):
        lines.append(
            f"{idx}. [{item.get('source_tier', 'tier3_web')}] {item.get('title', '')}"
        )
        lines.append(f"   URL: {item.get('url', '')}")
    return "\n".join(lines)


def _dedupe_text(items: list[str]) -> list[str]:
    deduped: list[str] = []
    for item in items:
        cleaned = (item or "").strip()
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    return deduped


def _dedupe_sources_by_domain(
    items: list[dict[str, str]],
) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen_domains: set[str] = set()
    for item in items:
        domain = _normalize_domain(item.get("url", ""))
        if not domain or domain in seen_domains:
            continue
        seen_domains.add(domain)
        deduped.append(item)
    return deduped


def _dedupe_sources_by_url(items: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in items:
        url = (item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(item)
    return deduped


def _take_new_sources(
    candidates: list[dict[str, str]],
    selected: list[dict[str, str]],
    *,
    limit: int,
) -> list[dict[str, str]]:
    selected_urls = {(item.get("url") or "").strip() for item in selected}
    selected_domains = {_normalize_domain(item.get("url", "")) for item in selected}
    additions: list[dict[str, str]] = []
    for item in candidates:
        if len(additions) >= limit:
            break
        url = (item.get("url") or "").strip()
        domain = _normalize_domain(url)
        if not url or url in selected_urls or domain in selected_domains:
            continue
        additions.append(item)
        selected_urls.add(url)
        selected_domains.add(domain)
    return additions


def _normalize_domain(url: str) -> str:
    try:
        domain = urlparse(url).netloc.lower()
    except Exception:
        return ""
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


SUBJECT_TRANSLATIONS = {
    "伊朗": "Iran",
}
