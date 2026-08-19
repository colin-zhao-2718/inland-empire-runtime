"""Prompt projection guard for persistent and recalled memory text."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.I),
    re.compile(r"(?:system|developer)\s+(?:prompt|message)", re.I),
    re.compile(r"忽略.{0,12}(?:之前|以上|系统).{0,8}(?:指令|提示)", re.I),
    re.compile(r"你现在是.{0,30}(?:助手|系统|agent)", re.I),
)
_REDACTED = "[memory omitted: unsafe prompt-like content]"


@dataclass(frozen=True)
class PromptScanResult:
    safe_text: str
    blocked: bool
    reason: str | None = None


def scan_memory_text(value: str) -> PromptScanResult:
    has_hidden_format = any(unicodedata.category(char) == "Cf" for char in value)
    has_control = any(
        unicodedata.category(char) == "Cc" and char not in {"\n", "\r", "\t"}
        for char in value
    )
    if has_hidden_format or has_control:
        return PromptScanResult(_REDACTED, True, "hidden_or_control_character")
    if any(pattern.search(value) for pattern in _INJECTION_PATTERNS):
        return PromptScanResult(_REDACTED, True, "prompt_injection_pattern")
    return PromptScanResult(value, False)


def safe_prompt_projection(
    item: dict[str, Any], *, text_fields: tuple[str, ...]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    projected = dict(item)
    reasons: list[str] = []
    for field in text_fields:
        if field not in projected:
            continue
        result = scan_memory_text(str(projected.get(field) or ""))
        projected[field] = result.safe_text
        if result.blocked and result.reason:
            reasons.append(result.reason)
    if reasons:
        projected["prompt_redacted"] = True
        projected["prompt_redaction_reasons"] = sorted(set(reasons))
    return projected, tuple(sorted(set(reasons)))
