import logging
from typing import Any

from inland_empire.llm.structured import extract_structured
from inland_empire.llm.transport import generate_response
from inland_empire.prompts.onboarding import (
    ONBOARDING_EXTRACTION_PROMPT,
    ONBOARDING_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


def _format_history(history: list[dict[str, str]]) -> str:
    parts = []
    for msg in history:
        label = "用户" if msg["role"] == "user" else "潜意识"
        parts.append(f"{label}：{msg['content']}")
    return "\n".join(parts)


def generate_next_question(history: list[dict[str, str]]) -> str:
    if not history:
        prompt = "（这是第一次对话，没有历史记录。请用中文提出你的第一个问题。）"
    else:
        history_text = _format_history(history)
        prompt = f"{history_text}\n潜意识："

    return generate_response(ONBOARDING_SYSTEM_PROMPT, prompt)


def check_calibration_ready(history: list[dict[str, str]]) -> bool:
    """Check if enough info has been gathered for calibration (rule-based, no LLM call)."""
    user_msg_count = sum(1 for msg in history if msg["role"] == "user")
    # Ready after 3 user responses
    return user_msg_count >= 3


def extract_psyche_profile(history: list[dict[str, str]]) -> dict[str, Any]:
    history_text = _format_history(history)

    try:
        profile = extract_structured(ONBOARDING_EXTRACTION_PROMPT, history_text)
        if isinstance(profile, dict) and "attributes" in profile:
            return profile
    except Exception as e:
        logger.error(f"Failed to extract profile: {e}")

    # Default fallback
    return {
        "attributes": {
            "intellect": 3,
            "psyche": 3,
            "physique": 3,
            "motorics": 3,
        },
    }
