"""Per-turn response-language helpers for adapter-provided UI preferences."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def response_language(state: Mapping[str, Any]) -> str:
    value = str((state.get("env_context") or {}).get("response_language") or "")
    return "en" if value.strip().lower() == "en" else "zh"


def response_language_instruction(state: Mapping[str, Any]) -> str:
    if response_language(state) != "en":
        return ""
    return (
        "\n\n[OUTPUT LANGUAGE — HIGHEST PRIORITY]\n"
        "Write every natural-language output field in English, including "
        "voice_line, intent, judgment, reasons, uncertainty, emotional_function, "
        "and the final synthesis. Do not output Chinese characters, even when "
        "earlier style or schema instructions mention Chinese. Keep canonical "
        "skill names unchanged."
    )
