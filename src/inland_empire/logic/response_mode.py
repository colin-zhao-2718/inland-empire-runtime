import os
import re
from typing import Literal

from pydantic import BaseModel, Field

from inland_empire.llm.client import extract_structured
from inland_empire.prompts.analysis import ANALYZE_RESPONSE_MODE_PROMPT

QUESTION_HINTS = ("?", "？", "吗", "呢", "是否")

SIGNAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "time_sensitive": (
        "现在",
        "最近",
        "最新",
        "今天",
        "当前",
        "today",
        "now",
        "currently",
        "current",
        "recently",
        "latest",
    ),
    "travel_safety": (
        "适合去",
        "能去",
        "可以去",
        "旅游",
        "旅行",
        "travel",
        "trip",
        "visa",
        "签证",
        "入境",
        "安全",
        "危险",
        "risk",
        "safe",
    ),
    "news": (
        "新闻",
        "headline",
        "breaking",
        "局势",
        "冲突",
        "war",
        "strike",
        "attack",
    ),
    "weather": (
        "天气",
        "气温",
        "下雨",
        "forecast",
        "weather",
        "storm",
    ),
    "policy": (
        "政策",
        "法规",
        "法律",
        "rule",
        "law",
        "regulation",
        "sanction",
    ),
    "market": (
        "价格",
        "汇率",
        "股票",
        "市场",
        "price",
        "stock",
        "market",
    ),
    "sports": (
        "比分",
        "赛况",
        "standings",
        "score",
        "schedule",
    ),
    "high_stakes": (
        "医疗",
        "medical",
        "药",
        "doctor",
        "finance",
        "投资",
        "税",
        "外交部",
        "领事",
        "terrorism",
        "拘押",
    ),
}

BACKGROUND_TYPE_BY_SIGNAL: dict[str, list[str]] = {
    "travel_safety": ["travel", "risk"],
    "news": ["news", "risk"],
    "weather": ["weather", "environment"],
    "policy": ["policy", "law"],
    "market": ["market"],
    "sports": ["sports"],
    "high_stakes": ["risk"],
}

ALLOWED_SIGNALS = set(SIGNAL_KEYWORDS)
ALLOWED_BACKGROUND_TYPES = {
    "travel",
    "risk",
    "news",
    "environment",
    "weather",
    "policy",
    "law",
    "market",
    "sports",
    "history",
    "geography",
}


class ResponseModeAnalysisResult(BaseModel):
    needs_background: bool = False
    background_types: list[str] = Field(default_factory=list)
    time_sensitivity: Literal["high", "low"] = "low"
    question_signals: list[str] = Field(default_factory=list)
    direct_answer_required: bool | None = None
    disable_lore_context: bool | None = None
    response_mode: Literal["grounded", "dramatic"] | None = None


class ResponseAnalysis(BaseModel):
    response_mode: Literal["grounded", "dramatic"]
    direct_answer_required: bool
    disable_lore_context: bool
    question_signals: list[str] = Field(default_factory=list)
    needs_background: bool
    background_types: list[str] = Field(default_factory=list)
    factuality_mode: Literal["strict", "none"]
    time_sensitivity: Literal["high", "low"]
    preferred_skills: list[str] = Field(default_factory=list)
    preferred_chorus_skills: list[str] = Field(default_factory=list)


def analyze_response_mode(message: str) -> ResponseAnalysis:
    # Literary/quoted analysis is answerable from the supplied text. In
    # particular, quoted crisis language must not accidentally trigger either
    # safety escalation or an unnecessary current-facts investigation.
    if _looks_interpretive_request(message):
        return ResponseAnalysis(
            response_mode="dramatic",
            direct_answer_required=True,
            disable_lore_context=False,
            question_signals=[],
            needs_background=False,
            background_types=[],
            factuality_mode="none",
            time_sensitivity="low",
            preferred_skills=["Conceptualization", "Logic"],
            preferred_chorus_skills=["Empathy", "Inland Empire"],
        )
    # Mode routing is a bounded classification problem with explicit keyword
    # contracts. Keep the deterministic path as the production default; an LLM
    # classifier can still be enabled for experiments without adding a blocking
    # network hop to every turn.
    if os.getenv("LLM_DYNAMIC_RESPONSE_MODE", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
    }:
        return _analyze_response_mode_heuristic(message)
    llm_analysis = _analyze_response_mode_with_llm(message)
    if llm_analysis is not None:
        return llm_analysis
    return _analyze_response_mode_heuristic(message)


def _looks_interpretive_request(message: str) -> bool:
    text = (message or "").lower()
    analysis_terms = (
        "台词",
        "剧情",
        "角色",
        "人物",
        "叙事",
        "隐喻",
        "象征",
        "这句",
        "character",
        "plot",
        "narrative",
        "line",
    )
    interpretation_terms = (
        "为什么",
        "如何",
        "怎么",
        "作用",
        "意味",
        "推动",
        "why",
        "how",
        "mean",
        "explain",
    )
    return any(term in text for term in analysis_terms) and any(
        term in text for term in interpretation_terms
    )


def _analyze_response_mode_with_llm(message: str) -> ResponseAnalysis | None:
    text = (message or "").strip()
    if not text:
        return _analyze_response_mode_heuristic(text)

    result = extract_structured(
        ANALYZE_RESPONSE_MODE_PROMPT,
        f"\n\n用户消息：{text}",
        schema=ResponseModeAnalysisResult,
    )
    if not isinstance(result, dict) or not result:
        return None

    raw_signals = result.get("question_signals", [])
    question_signals = [
        signal
        for signal in raw_signals
        if isinstance(signal, str) and signal in ALLOWED_SIGNALS
    ]

    raw_background_types = result.get("background_types", [])
    background_types = [
        item
        for item in raw_background_types
        if isinstance(item, str) and item in ALLOWED_BACKGROUND_TYPES
    ]
    background_types = _dedupe(background_types)
    question_signals = _dedupe(question_signals)

    needs_background = bool(result.get("needs_background"))
    if background_types:
        needs_background = True

    response_mode = "grounded" if needs_background else "dramatic"
    direct_answer_raw = result.get("direct_answer_required")
    disable_lore_raw = result.get("disable_lore_context")
    direct_answer_required = (
        needs_background if direct_answer_raw is None else bool(direct_answer_raw)
    )
    direct_answer_required = direct_answer_required or any(
        token in text for token in QUESTION_HINTS
    )
    disable_lore_context = (
        needs_background if disable_lore_raw is None else bool(disable_lore_raw)
    )
    time_sensitivity = "high" if result.get("time_sensitivity") == "high" else "low"

    preferred_skills = _preferred_anchor_skills(background_types)
    preferred_chorus_skills = _preferred_chorus_skills(background_types)

    return ResponseAnalysis(
        response_mode=response_mode,
        direct_answer_required=direct_answer_required,
        disable_lore_context=disable_lore_context,
        question_signals=question_signals,
        needs_background=needs_background,
        background_types=background_types,
        factuality_mode="strict" if needs_background else "none",
        time_sensitivity=time_sensitivity,
        preferred_skills=preferred_skills,
        preferred_chorus_skills=preferred_chorus_skills,
    )


def _analyze_response_mode_heuristic(message: str) -> ResponseAnalysis:
    text = (message or "").strip()
    lowered = text.lower()
    signals: list[str] = []

    for signal, keywords in SIGNAL_KEYWORDS.items():
        if any(keyword in text or keyword in lowered for keyword in keywords):
            signals.append(signal)

    has_question_form = any(token in text for token in QUESTION_HINTS)
    looks_practical = _looks_practical(text)
    # Temporal words alone (for example, "今天终于做完了") describe when an
    # experience happened; they do not make it a current-facts investigation.
    substantive_signals = [signal for signal in signals if signal != "time_sensitive"]
    needs_background = bool(substantive_signals or (has_question_form and looks_practical))

    background_types = _infer_background_types(signals, text, lowered)
    factuality_mode = "strict" if needs_background else "none"
    time_sensitivity = "high" if "time_sensitive" in signals else "low"
    response_mode = "grounded" if needs_background else "dramatic"
    direct_answer_required = needs_background or has_question_form
    disable_lore_context = needs_background

    preferred_skills = _preferred_anchor_skills(background_types)
    preferred_chorus_skills = _preferred_chorus_skills(background_types)

    return ResponseAnalysis(
        response_mode=response_mode,
        direct_answer_required=direct_answer_required,
        disable_lore_context=disable_lore_context,
        question_signals=signals,
        needs_background=needs_background,
        background_types=background_types,
        factuality_mode=factuality_mode,
        time_sensitivity=time_sensitivity,
        preferred_skills=preferred_skills,
        preferred_chorus_skills=preferred_chorus_skills,
    )


def _infer_background_types(signals: list[str], text: str, lowered: str) -> list[str]:
    background_types: list[str] = []
    for signal in signals:
        background_types.extend(BACKGROUND_TYPE_BY_SIGNAL.get(signal, []))

    if "历史" in text or "history" in lowered:
        background_types.append("history")
    if "地点" in text or "城市" in text or "国家" in text:
        background_types.append("geography")

    return _dedupe(background_types)


def _preferred_anchor_skills(background_types: list[str]) -> list[str]:
    if "weather" in background_types or "environment" in background_types:
        return ["Encyclopedia", "Shivers"]
    if "travel" in background_types or "risk" in background_types:
        return ["Encyclopedia", "Logic"]
    if "history" in background_types:
        return ["Encyclopedia"]
    return ["Encyclopedia", "Logic"]


def _preferred_chorus_skills(background_types: list[str]) -> list[str]:
    if "travel" in background_types or "risk" in background_types:
        return ["Half Light", "Inland Empire", "Endurance", "Volition"]
    if "weather" in background_types or "environment" in background_types:
        return ["Inland Empire", "Composure"]
    if "history" in background_types:
        return ["Conceptualization", "Rhetoric"]
    return ["Volition", "Inland Empire"]


def _looks_practical(text: str) -> bool:
    if not text or len(text) <= 4:
        return False
    return bool(
        re.search(
            r"(适合|能不能|可不可以|要不要|如何|怎么|是否|建议|风险|安全|影响|区别|推荐|现状|局势)",
            text,
        )
    )


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped
