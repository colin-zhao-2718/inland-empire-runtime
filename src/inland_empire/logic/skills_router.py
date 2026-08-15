import logging

from inland_empire.config import dynamic_skill_routing_enabled
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.llm.structured import extract_structured
from inland_empire.persona.skills_library import SKILLS
from inland_empire.prompts.cognition import (
    SKILLS_ROUTER_PROMPT,
    format_compact_memory_context,
)

logger = logging.getLogger(__name__)

DEFAULT_POLYPHONY = ["Logic", "Volition", "Inland Empire"]


def background_anchor_skills(background_types: list[str]) -> list[str]:
    """Canonical preferred anchor skills for a background-type signal set.

    Single owner of the background → preferred-skill mapping; consumed by the
    cognition node's fallback and the response-mode analysis.
    """
    if "weather" in background_types or "environment" in background_types:
        return ["Encyclopedia", "Shivers"]
    if "travel" in background_types or "risk" in background_types:
        return ["Encyclopedia", "Logic"]
    if "history" in background_types:
        return ["Encyclopedia"]
    return ["Encyclopedia"]


def background_chorus_skills(background_types: list[str]) -> list[str]:
    """Canonical preferred chorus skills for a background-type signal set.

    The travel/risk entry lists four skills; consumers apply their own caps
    (the cognition node keeps at most three).
    """
    if "travel" in background_types or "risk" in background_types:
        return ["Half Light", "Inland Empire", "Endurance", "Volition"]
    if "weather" in background_types or "environment" in background_types:
        return ["Inland Empire", "Composure"]
    if "history" in background_types:
        return ["Conceptualization", "Rhetoric"]
    return ["Volition", "Inland Empire"]


async def route_skills(
    user_psyche: UserPsyche,
    user_message: str,
    chat_history: list[dict] | None = None,
    user_memory_context: dict | None = None,
) -> list[str]:
    if not dynamic_skill_routing_enabled():
        return _deterministic_skill_route(user_message)
    skills_text = ""
    for s in SKILLS:
        skills_text += f"- {s.name} ({s.attribute}): {s.description}\n"

    history_context = "无显著记忆"
    if chat_history:
        history_lines = []
        for msg in chat_history[-4:]:  # 取最近两轮
            role = "USER" if msg["role"] == "user" else "ASSISTANT"
            history_lines.append(f"[{role}]: {msg['content'][:100]}...")
        history_context = "\n".join(history_lines)

    # 修复：从 base_attributes 字典中提取属性值
    prompt = SKILLS_ROUTER_PROMPT.format(
        intellect=user_psyche.base_attributes.get("intellect", 3),
        psyche=user_psyche.base_attributes.get("psyche", 3),
        physique=user_psyche.base_attributes.get("physique", 3),
        motorics=user_psyche.base_attributes.get("motorics", 3),
        history_context=history_context,
        memory_context=format_compact_memory_context(user_memory_context),
        skills_list=skills_text,
        user_message=user_message,
    )

    # Default polyphonic set for when LLM routing under-performs
    default_polyphony = DEFAULT_POLYPHONY

    try:
        result = extract_structured("", prompt)
        if isinstance(result, list):
            valid_names = [s.name for s in SKILLS]
            filtered = [name for name in result if name in valid_names]
            # Pad to at least 3 voices if the LLM returned fewer
            for default in default_polyphony:
                if len(filtered) >= 3:
                    break
                if default not in filtered:
                    filtered.append(default)
            return filtered[:3]
    except Exception as e:
        logger.error(f"Error in routing skills: {e}")

    return default_polyphony


def _deterministic_skill_route(message: str) -> list[str]:
    text = (message or "").lower()
    if any(token in text for token in ("写", "独白", "雨", "梦", "write", "scene")):
        return ["Inland Empire", "Shivers", "Conceptualization"]
    if any(
        token in text
        for token in ("为什么", "如何", "角色", "台词", "why", "how", "character")
    ):
        return ["Logic", "Empathy", "Inland Empire"]
    if any(
        token in text
        for token in ("难过", "痛苦", "安静", "失业", "laid off", "quiet", "sad")
    ):
        return ["Empathy", "Volition", "Inland Empire"]
    return ["Logic", "Volition", "Inland Empire"]
