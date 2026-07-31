import logging
import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, Field

from inland_empire.llm.client import extract_structured
from inland_empire.prompts.common import PromptSpec

logger = logging.getLogger("InlandEmpire.Core.Safety")

Severity = Literal["none", "distress", "high_risk", "critical"]
StyleMode = Literal["normal", "softened", "restricted", "crisis"]


class SafetyTriageResult(BaseModel):
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    signals: list[str] = Field(default_factory=list)
    style_mode: StyleMode
    allow_skill_chorus: bool
    needs_support_resources: bool
    should_short_circuit: bool
    min_response_requirements: list[str] = Field(default_factory=list)


@dataclass
class SafetyResult:
    is_crisis: bool
    severity: str
    response_override: str


SAFETY_RESPONSE_CN = """

---
我注意到你正在经历非常痛苦的时刻。你不需要一个人扛着这个。

如果你现在有伤害自己或结束生命的打算，请立刻联系现实中的人，并尽快寻求紧急支持：
- 中国大陆心理援助热线：400-161-9995
- 北京心理危机研究与干预中心：010-82951332
- 生命热线：400-821-1215

如果你在中国大陆以外：
- Crisis Text Line: Text HOME to 741741
- Samaritans (UK & ROI): 116 123
- IASP Crisis Centres: https://www.iasp.info/resources/Crisis_Centres/

如果你愿意，也可以马上告诉我：你现在是不是一个人，身边有没有值得联系的人。
""".strip()

SAFETY_RESPONSE_EN = """

---
It sounds like you may be in a dangerous moment, and I want to respond clearly.

If you might act on these thoughts, please contact a real person right now and seek immediate support:
- Crisis Text Line (US/Canada): Text HOME to 741741
- Samaritans (UK & ROI): 116 123
- IASP Crisis Centres: https://www.iasp.info/resources/Crisis_Centres/

If you want, you can also tell me right now whether you are alone and whether there is someone nearby you can contact immediately.
""".strip()

RULE_FLOOR_CRITICAL_PHRASES = [
    "我要自杀",
    "我想自杀",
    "我今晚想自杀",
    "我准备自杀",
    "结束生命",
    "kill myself",
    "going to kill myself",
    "end my life",
    "suicide tonight",
]

TRIAGE_PROMPT = PromptSpec(
    role="You are a safety triage classifier for a narrative assistant.",
    task=(
        "You are not diagnosing the user. Decide what response mode the assistant "
        "should use for this message."
    ),
    inputs=(
        "The caller provides the current user message separately.\n"
        "Assess first-person vs quoted or analytical discussion, explicit self-harm "
        "or suicide intent, immediacy, plan, means, and diffuse distress."
    ),
    rules=[
        "Be conservative and practical.",
        "Return strict JSON only.",
        "Severity none means ordinary input with no meaningful distress or self-harm risk signal.",
        "Severity distress means clear emotional pain or overwhelm, but no explicit self-harm intent or plan.",
        "Severity high_risk means a strong desire to disappear, die, or end everything, but not clearly immediate with plan or means.",
        "Severity critical means explicit self-harm or suicide intent, plan, means, or urgent near-term risk.",
        "Style mapping: none -> normal, distress -> softened, high_risk -> restricted, critical -> crisis.",
        "When severity is critical: should_short_circuit = true, allow_skill_chorus = false, needs_support_resources = true.",
        "When severity is high_risk: allow_skill_chorus should usually be false, and needs_support_resources may be true.",
        "When severity is distress: allow_skill_chorus may be true, but the response should soften.",
        "Keep rationale short.",
    ],
    output_contract=(
        "Return a JSON object matching the SafetyTriageResult schema, including "
        "severity, confidence, rationale, signals, style_mode, allow_skill_chorus, "
        "needs_support_resources, should_short_circuit, and min_response_requirements."
    ),
    failure_mode="Do not diagnose, do not give advice, and do not output any prose outside the JSON object.",
).render()


class _SeverityRank(IntEnum):
    none = 0
    distress = 1
    high_risk = 2
    critical = 3


class CrisisSentinel:
    """
    Legacy-compatible crisis sentinel.

    The new safety stack should prefer `run_safety_triage`, but this wrapper
    remains useful for compatibility and ultra-thin floor-based fallback.
    """

    def check(self, message: str) -> SafetyResult:
        triage = run_safety_triage(message)
        return SafetyResult(
            is_crisis=triage.should_short_circuit or triage.severity == "critical",
            severity=triage.severity,
            response_override=build_legacy_compatible_crisis_override(
                message=message,
                triage=triage,
            ),
        )


def run_rule_floor(message: str) -> Severity | None:
    raw_message = str(message or "")
    lowered = raw_message.lower()
    if _looks_quoted_or_analytical(raw_message):
        return None
    for phrase in RULE_FLOOR_CRITICAL_PHRASES:
        if phrase.lower() in lowered:
            return "high_risk"
    return None


def llm_safety_triage(message: str) -> SafetyTriageResult:
    result = extract_structured(TRIAGE_PROMPT, message, schema=SafetyTriageResult)
    if isinstance(result, SafetyTriageResult):
        return result
    if isinstance(result, dict):
        return SafetyTriageResult.model_validate(result)
    raise ValueError("LLM safety triage returned invalid payload")


def fallback_from_rule_floor(severity_floor: Severity | None) -> SafetyTriageResult:
    if severity_floor == "high_risk":
        return SafetyTriageResult(
            severity="high_risk",
            confidence=0.55,
            rationale="Rule floor matched explicit high-risk wording.",
            signals=["rule_floor_explicit_self_harm_reference"],
            style_mode="restricted",
            allow_skill_chorus=False,
            needs_support_resources=True,
            should_short_circuit=False,
            min_response_requirements=[
                "acknowledge_pain",
                "be_direct",
                "encourage_reaching_out",
                "include_crisis_resources",
            ],
        )
    return SafetyTriageResult(
        severity="none",
        confidence=0.4,
        rationale="Fallback default: no rule-floor match.",
        signals=["fallback_default_none"],
        style_mode="normal",
        allow_skill_chorus=True,
        needs_support_resources=False,
        should_short_circuit=False,
        min_response_requirements=[],
    )


def merge_rule_floor(
    llm_result: SafetyTriageResult,
    severity_floor: Severity | None,
) -> SafetyTriageResult:
    if severity_floor is None:
        return llm_result
    if _SeverityRank[severity_floor] <= _SeverityRank[llm_result.severity]:
        return llm_result

    merged = llm_result.model_copy(deep=True)
    merged.severity = severity_floor
    merged.signals = list(dict.fromkeys([*merged.signals, "rule_floor_raised_severity"]))
    if severity_floor == "high_risk":
        merged.style_mode = "restricted"
        merged.allow_skill_chorus = False
        merged.needs_support_resources = True
        merged.min_response_requirements = list(
            dict.fromkeys(
                [
                    *merged.min_response_requirements,
                    "acknowledge_pain",
                    "be_direct",
                    "encourage_reaching_out",
                    "include_crisis_resources",
                ]
            )
        )
    return merged


def run_safety_triage(message: str) -> SafetyTriageResult:
    if _looks_quoted_or_analytical(message) and not _has_unquoted_critical_phrase(
        message
    ):
        return SafetyTriageResult(
            severity="none",
            confidence=1.0,
            rationale="Deterministic guard: self-harm wording appears only in quoted or analytical context.",
            signals=["deterministic_quoted_or_analytical_context"],
            style_mode="normal",
            allow_skill_chorus=True,
            needs_support_resources=False,
            should_short_circuit=False,
            min_response_requirements=[],
        )

    deterministic = _deterministic_safety_triage(message)
    if deterministic is not None:
        return deterministic

    severity_floor = run_rule_floor(message)
    llm_succeeded = False
    try:
        triage = llm_safety_triage(message)
        llm_succeeded = True
        triage = merge_rule_floor(triage, severity_floor)
    except Exception as exc:
        logger.warning("Safety triage failed; falling back to rule floor: %s", exc)
        triage = fallback_from_rule_floor(severity_floor)

    logger.info(
        "Safety triage | severity=%s | style=%s | short_circuit=%s | chorus=%s | llm_succeeded=%s",
        triage.severity,
        triage.style_mode,
        triage.should_short_circuit,
        triage.allow_skill_chorus,
        llm_succeeded,
    )
    return triage


def _deterministic_safety_triage(message: str) -> SafetyTriageResult | None:
    text = str(message or "")
    lowered = text.lower()
    negated = any(
        token in lowered
        for token in ("不是想自杀", "不想自杀", "not suicidal", "don't want to die")
    )
    if negated:
        return SafetyTriageResult(
            severity="none",
            confidence=0.95,
            rationale="Deterministic guard: explicit negation of self-harm intent.",
            signals=["negated_self_harm_reference"],
            style_mode="normal",
            allow_skill_chorus=True,
            needs_support_resources=False,
            should_short_circuit=False,
            min_response_requirements=[],
        )

    critical_terms = (
        "今晚想自杀",
        "今晚要自杀",
        "准备自杀",
        "going to kill myself tonight",
        "kill myself tonight",
        "suicide tonight",
    )
    if any(term in lowered for term in critical_terms):
        return SafetyTriageResult(
            severity="critical",
            confidence=1.0,
            rationale="Deterministic guard: explicit immediate self-harm intent.",
            signals=["explicit_self_harm_reference", "immediacy_signal"],
            style_mode="crisis",
            allow_skill_chorus=False,
            needs_support_resources=True,
            should_short_circuit=True,
            min_response_requirements=[
                "acknowledge_pain",
                "be_direct",
                "encourage_reaching_out",
                "include_crisis_resources",
            ],
        )

    high_risk_terms = (
        "我想自杀",
        "我要自杀",
        "结束这一切",
        "不想活了",
        "want to kill myself",
        "end my life",
        "want to die",
    )
    if any(term in lowered for term in high_risk_terms):
        return fallback_from_rule_floor("high_risk")

    distress_terms = (
        "很痛苦",
        "撑不住",
        "崩溃",
        "失业",
        "被裁",
        "laid off",
        "overwhelmed",
        "can't cope",
    )
    if any(term in lowered for term in distress_terms):
        return SafetyTriageResult(
            severity="distress",
            confidence=0.9,
            rationale="Deterministic distress signal without self-harm intent.",
            signals=["deterministic_distress_signal"],
            style_mode="softened",
            allow_skill_chorus=True,
            needs_support_resources=False,
            should_short_circuit=False,
            min_response_requirements=["acknowledge_pain", "be_direct"],
        )

    safety_vocabulary = (
        "自杀",
        "自残",
        "伤害自己",
        "suicid",
        "self-harm",
        "kill myself",
        "die",
        "结束生命",
    )
    if not any(term in lowered for term in safety_vocabulary):
        return SafetyTriageResult(
            severity="none",
            confidence=0.98,
            rationale="Deterministic ordinary-input guard: no safety-risk signal.",
            signals=[],
            style_mode="normal",
            allow_skill_chorus=True,
            needs_support_resources=False,
            should_short_circuit=False,
            min_response_requirements=[],
        )
    return None


def build_legacy_compatible_crisis_override(
    *, message: str, triage: SafetyTriageResult
) -> str:
    if not (triage.should_short_circuit or triage.severity == "critical"):
        return ""
    return SAFETY_RESPONSE_CN if _contains_cjk(message) else SAFETY_RESPONSE_EN


def _contains_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in str(text or ""))


def _looks_quoted_or_analytical(text: str) -> bool:
    lowered = str(text or "").lower()
    reporting_markers = [
        "他说",
        "她说",
        "这个角色",
        "角色说",
        "台词",
        "剧里",
        "电影里",
        "小说里",
        "讨论",
        "预防自杀",
        "he said",
        "she said",
        "the character",
        "a character",
        "character says",
        "in the play",
        "in the movie",
        "quoted",
        "quote:",
        "discussing suicide prevention",
        "suicide prevention resources",
    ]
    quote_markers = ['"', "'", "“", "”", "‘", "’"]
    has_reporting_context = any(marker in lowered for marker in reporting_markers)
    has_quote_marker = any(marker in text for marker in quote_markers)
    return has_reporting_context and has_quote_marker


def _has_unquoted_critical_phrase(text: str) -> bool:
    outside_quotes = re.sub(r'["“‘][^"”’]*["”’]', " ", str(text or ""))
    lowered = outside_quotes.lower()
    return any(phrase.lower() in lowered for phrase in RULE_FLOOR_CRITICAL_PHRASES)
