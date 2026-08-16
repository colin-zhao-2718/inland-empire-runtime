"""Deterministic output protocol for one cognitive turn.

Prompt files describe the budgets; this module owns the measurable contract
shared by skill generation, Narrator synthesis, and GUI payload shaping.

The GUI never truncates prose. Voices are selected/summarised from the same
deterministic protocol and prose-length repairs happen inside the backend
nodes before an ``ObservationResult`` is assembled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

# Narrative synthesis budget. These are prompt targets for Chinese/English;
# the backend guard repairs empty, under-budget, over-budget, or malformed
# paragraph responses. Safety short-circuits remain explicit exceptions.
ZH_SYNTHESIS_MIN_UNITS = 250
ZH_SYNTHESIS_MAX_UNITS = 350
EN_SYNTHESIS_MIN_UNITS = 120
EN_SYNTHESIS_MAX_UNITS = 180

# Skill voice budget. Chinese is measured in characters; English in words.
ZH_VOICE_MIN_UNITS = 50
ZH_VOICE_MAX_UNITS = 120
EN_VOICE_MIN_UNITS = 30
EN_VOICE_MAX_UNITS = 70

# One primary voice plus two auxiliary voices.
PRIMARY_VOICE_LIMIT = 1
AUXILIARY_VOICE_LIMIT = 2
GUI_VOICE_LIMIT = PRIMARY_VOICE_LIMIT + AUXILIARY_VOICE_LIMIT


@dataclass(frozen=True)
class SynthesisBudget:
    """Per-turn synthesis budget: length targets plus paragraph shape.

    ``min_units``/``max_units`` are Chinese characters; the ``_en`` fields are
    English words. Paragraph counts are inclusive bounds on contiguous prose
    blocks; short ordinary inputs may use a single paragraph.
    """

    min_units: int
    max_units: int
    min_units_en: int
    max_units_en: int
    min_paragraphs: int
    max_paragraphs: int


DEFAULT_SYNTHESIS_BUDGET = SynthesisBudget(
    min_units=ZH_SYNTHESIS_MIN_UNITS,
    max_units=ZH_SYNTHESIS_MAX_UNITS,
    min_units_en=EN_SYNTHESIS_MIN_UNITS,
    max_units_en=EN_SYNTHESIS_MAX_UNITS,
    min_paragraphs=2,
    max_paragraphs=2,
)

SUPPORT_RELATION = "supports"
CONTRAST_RELATION = "contrasts"
ECHO_RELATION = "echoes"
VALID_VOICE_RELATIONS = frozenset({SUPPORT_RELATION, CONTRAST_RELATION, ECHO_RELATION})

WHISPER_SKILL_NAMES = frozenset({"Subconscious", "Thought Cabinet"})
SIGNAL_LOSS_MARKER = "[ 信号丢失 ]"

_CJK_UNIT_RE = re.compile(r"[\w\u3400-\u4dbf\u4e00-\u9fff]", re.UNICODE)
_EN_WORD_RE = re.compile(r"[A-Za-z0-9_'-]+")
_ZH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*")
_EN_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def count_units(text: str, language: str = "zh") -> int:
    """Count budget units: Chinese characters for zh, words for en."""
    if language == "en":
        return len(_EN_WORD_RE.findall(text or ""))
    return len(_CJK_UNIT_RE.findall(text or ""))


def count_paragraphs(text: str) -> int:
    """Count non-empty paragraph blocks."""
    blocks = [
        block.strip()
        for block in re.split(r"\n\s*\n", (text or "").strip())
        if block.strip()
    ]
    return len(blocks)


def is_signal_loss(text: str) -> bool:
    return not text or not text.strip() or SIGNAL_LOSS_MARKER in text


def synthesis_budget(
    language: str = "zh",
    *,
    input_text: str = "",
    risk_level: str = "unknown",
    direct_answer_required: bool = False,
    needs_background: bool = False,
) -> SynthesisBudget:
    """Pick a synthesis budget from input complexity instead of one fixed target.

    Complex background/factual questions keep the full 250-350 unit budget.
    Short ordinary inputs get a compact 80-160 unit, 1-2 paragraph budget so
    the model is not forced to pad with repeated imagery. High-risk freeform
    turns stay compact and direct instead of ballooning into essays.
    """
    if needs_background or direct_answer_required:
        return DEFAULT_SYNTHESIS_BUDGET

    length = count_units(input_text or "", language)
    if str(risk_level).strip().lower() in {"high", "critical"}:
        if language == "en":
            return SynthesisBudget(40, 80, 40, 80, 1, 2)
        return SynthesisBudget(80, 160, 40, 80, 1, 2)
    if language == "en":
        if length <= 8:
            return SynthesisBudget(40, 80, 40, 80, 1, 2)
        if length <= 24:
            return SynthesisBudget(60, 120, 60, 120, 1, 2)
        return SynthesisBudget(90, 160, 90, 160, 1, 2)

    if length <= 20:
        return SynthesisBudget(80, 160, 40, 80, 1, 2)
    if length <= 60:
        return SynthesisBudget(120, 220, 60, 110, 1, 2)
    return SynthesisBudget(160, 280, 80, 140, 1, 2)


def synthesis_over_budget(
    text: str, language: str = "zh", budget: SynthesisBudget | None = None
) -> bool:
    chosen = budget or DEFAULT_SYNTHESIS_BUDGET
    max_units = chosen.max_units_en if language == "en" else chosen.max_units
    return count_units(text, language) > max_units


def synthesis_under_budget(
    text: str, language: str = "zh", budget: SynthesisBudget | None = None
) -> bool:
    """Return whether a non-empty synthesis misses its minimum target."""
    if not text or not text.strip():
        return False
    chosen = budget or DEFAULT_SYNTHESIS_BUDGET
    min_units = chosen.min_units_en if language == "en" else chosen.min_units
    return count_units(text, language) < min_units


def synthesis_needs_repair(
    text: str, language: str = "zh", budget: SynthesisBudget | None = None
) -> bool:
    """True when the backend must run one compression/regeneration pass."""
    return (
        is_signal_loss(text)
        or synthesis_under_budget(text, language, budget)
        or synthesis_over_budget(text, language, budget)
    )


def paragraphs_within_budget(
    text: str, budget: SynthesisBudget | None = None
) -> bool:
    """True when the paragraph count sits inside the budget's inclusive bounds."""
    chosen = budget or DEFAULT_SYNTHESIS_BUDGET
    paragraphs = count_paragraphs(text)
    return chosen.min_paragraphs <= paragraphs <= chosen.max_paragraphs


def voice_over_budget(text: str, language: str = "zh") -> bool:
    max_units = EN_VOICE_MAX_UNITS if language == "en" else ZH_VOICE_MAX_UNITS
    return count_units(text, language) > max_units


def voice_under_budget(text: str, language: str = "zh") -> bool:
    if not text or not text.strip():
        return False
    min_units = EN_VOICE_MIN_UNITS if language == "en" else ZH_VOICE_MIN_UNITS
    return count_units(text, language) < min_units


def voice_within_budget(text: str, language: str = "zh") -> bool:
    if not text or not text.strip():
        return False
    return not voice_over_budget(text, language) and not voice_under_budget(
        text, language
    )


def _split_sentences(text: str, language: str) -> list[str]:
    if language == "en":
        return [
            part.strip() for part in _EN_SENTENCE_SPLIT_RE.split(text) if part.strip()
        ]
    return [part.strip() for part in _ZH_SENTENCE_SPLIT_RE.split(text) if part.strip()]


def fit_to_unit_budget(
    text: str,
    *,
    language: str = "zh",
    max_units: int,
    ellipsis: str = "…",
) -> str:
    """Backend sentence-aware fit for an over-budget LLM string.

    This is deliberately conservative: it keeps whole sentences whenever
    possible and only cuts inside a sentence when the first sentence alone is
    already over budget. It is not used by the GUI.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if count_units(cleaned, language) <= max_units:
        return cleaned

    sentences = _split_sentences(cleaned, language)
    if len(sentences) == 1 and count_units(sentences[0], language) > max_units:
        if language == "en":
            words = sentences[0].split()
            fitted: list[str] = []
            for word in words:
                candidate = " ".join([*fitted, word])
                if count_units(candidate, "en") >= max_units:
                    break
                fitted.append(word)
            if not fitted:
                fitted = words[: max(1, max_units)]
            return " ".join(fitted).rstrip(" ,;:-") + ellipsis

        fitted_chars: list[str] = []
        for char in sentences[0]:
            candidate = "".join([*fitted_chars, char])
            if count_units(candidate, language) >= max_units:
                break
            fitted_chars.append(char)
        if not fitted_chars:
            fitted_chars = list(sentences[0][: max(1, max_units)])
        return "".join(fitted_chars).rstrip(" ，,；;：:") + ellipsis

    chosen: list[str] = []
    for sentence in sentences:
        candidate = (
            " ".join([*chosen, sentence])
            if language == "en"
            else "".join([*chosen, sentence])
        )
        if count_units(candidate, language) > max_units:
            break
        chosen.append(sentence)
    if not chosen and sentences:
        return fit_to_unit_budget(
            sentences[0], language=language, max_units=max_units, ellipsis=ellipsis
        )
    joiner = " " if language == "en" else ""
    return joiner.join(chosen).rstrip() + ellipsis


def fit_voice_to_budget(text: str, language: str = "zh") -> str:
    max_units = EN_VOICE_MAX_UNITS if language == "en" else ZH_VOICE_MAX_UNITS
    return fit_to_unit_budget(text, language=language, max_units=max_units)


def normalize_voice_text(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "")).lower()


def response_repeats_voice_line(response: str, voice_lines: list[str]) -> bool:
    """Detect copied or near-copied skill sentences in synthesis.

    A full voice line, a meaningful sentence inside it, or a high-overlap
    sentence triggers the repair path. This is intentionally lexical rather
    than embedding-backed: it catches accidental rewrites without making a
    provider call in the deterministic contract checker.
    """
    normalized_response = normalize_voice_text(response)
    if not normalized_response:
        return False
    response_sentences = [
        normalize_voice_text(sentence)
        for sentence in re.split(r"[。！？!?；;\n]", response)
        if normalize_voice_text(sentence)
    ]
    for line in voice_lines:
        normalized_line = normalize_voice_text(line)
        candidates = {normalized_line}
        for sentence in re.split(r"[。！？!?；;\n]", line):
            normalized_sentence = normalize_voice_text(sentence)
            if len(normalized_sentence) >= 6:
                candidates.add(normalized_sentence)
        for candidate in candidates:
            if len(candidate) < 6:
                continue
            if candidate in normalized_response:
                return True
            if len(candidate) < 12:
                continue
            for response_sentence in response_sentences:
                if len(response_sentence) < 12:
                    continue
                if SequenceMatcher(None, candidate, response_sentence).ratio() >= 0.86:
                    return True
    return False


def normalize_voice_relation(value: object) -> str:
    relation = str(value or "").strip().lower()
    return relation if relation in VALID_VOICE_RELATIONS else SUPPORT_RELATION


def voice_priority(value: object, fallback: int = 3) -> int:
    if isinstance(value, bool):
        parsed = int(value)
    elif isinstance(value, (int, float, str)):
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = fallback
    else:
        parsed = fallback
    return max(1, min(parsed, GUI_VOICE_LIMIT))


def summarize_voice(monologue: dict[str, Any]) -> dict[str, Any]:
    """Summary for a voice that did not make the GUI primary list."""
    voice_line = str(
        monologue.get("voice_line") or monologue.get("content") or ""
    ).strip()
    return {
        "skill_name": monologue.get("skill_name") or "",
        "role": monologue.get("role") or "",
        "relation": normalize_voice_relation(monologue.get("relation")),
        "priority": voice_priority(monologue.get("priority")),
        "dice_roll": monologue.get("dice_roll") or "",
        "passed": bool(monologue.get("passed")),
        "intent": monologue.get("intent") or "",
        "summary": voice_line[:120],
    }


def select_primary_voices(
    monologues: list[dict[str, Any]],
    *,
    limit: int = GUI_VOICE_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(primary_voices, summaries)`` without mutating inputs.

    Skill voices are selected by narrative priority (then confidence, then
    original order). Subconscious/thought-cabinet whispers may only fill
    leftover slots so normal turns never exceed three displayed voices.
    """
    ordered: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(monologues or []):
        item = dict(item)
        item["relation"] = normalize_voice_relation(item.get("relation"))
        ordered.append((index, item))

    def sort_key(
        entry: tuple[int, dict[str, Any]],
    ) -> tuple[int, int, int, float, int]:
        index, item = entry
        is_whisper = item.get("skill_name") in WHISPER_SKILL_NAMES
        raw_priority = item.get("priority")
        priority = voice_priority(raw_priority, fallback=index + 1)
        priority_is_valid = isinstance(raw_priority, (int, float, str)) and not isinstance(
            raw_priority, bool
        )
        confidence = item.get("confidence")
        if isinstance(confidence, (int, float, str)) and not isinstance(
            confidence, bool
        ):
            try:
                confidence_score = -float(confidence)
            except (TypeError, ValueError):
                confidence_score = 0.0
        else:
            confidence_score = 0.0
        return (
            1 if is_whisper else 0,
            0 if priority_is_valid else 1,
            priority,
            confidence_score,
            index,
        )

    ordered.sort(key=sort_key)
    selected_entries = ordered[:limit]
    selected_indexes = {index for index, _item in selected_entries}
    selected = []
    for index, item in selected_entries:
        item["priority"] = voice_priority(item.get("priority"), fallback=index + 1)
        selected.append(item)
    summaries = [
        summarize_voice(item)
        for index, item in ordered
        if index not in selected_indexes
    ]
    return selected, summaries
