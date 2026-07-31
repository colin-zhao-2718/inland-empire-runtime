from __future__ import annotations

from typing import Any

from inland_empire.llm.local_embedding import embedding_fingerprint
from inland_empire.llm.providers import chat as llm_provider
from inland_empire.persistence.runtime_store import (
    runtime_backend_name,
    vector_backend_name,
)


def format_turn_trace(trace: dict[str, Any]) -> str:
    """Render a compact, payload-free trace for CLI demos and debugging."""
    mode = str(trace.get("mode") or "expressive")
    lines = ["━━━ Agent Trace ━━━", f"Route      {mode}"]

    plan = trace.get("plan")
    if isinstance(plan, dict):
        goal = _one_line(plan.get("goal"), limit=100)
        if goal:
            lines.append(f"Plan       {goal}")
        for index, step in enumerate(plan.get("steps") or [], start=1):
            if isinstance(step, dict):
                step_id = step.get("id") or f"step-{index}"
                tool = step.get("tool") or "unknown"
                dependencies = step.get("depends_on") or []
                dependency_note = f" after {', '.join(map(str, dependencies))}" if dependencies else ""
                purpose = _one_line(step.get("purpose"), limit=80)
                purpose_note = f" — {purpose}" if purpose else ""
                lines.append(f"  {index}. {step_id}: {tool}{dependency_note}{purpose_note}")
            else:
                lines.append(f"  {index}. {step}")
    elif mode == "investigative":
        lines.append("Plan       unavailable")

    tool_calls = trace.get("tool_calls") or []
    if tool_calls:
        lines.append("Tools")
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            status = "✓" if call.get("status") == "ok" else "✗"
            step_id = call.get("step_id") or "unknown"
            tool = call.get("tool")
            tool_note = f" ({tool})" if tool else ""
            evidence_count = int(call.get("evidence_count") or 0)
            lines.append(f"  {status} {step_id}{tool_note}: {evidence_count} evidence")

    evidence_count = int(trace.get("evidence_count") or 0)
    budget = trace.get("budget") or {}
    lines.append(f"Evidence   {evidence_count} item{'s' if evidence_count != 1 else ''}")
    lines.append(
        "Budget     "
        f"steps {int(budget.get('steps_used') or 0)}/{int(budget.get('max_steps') or 0)}, "
        f"replans {int(budget.get('replans_used') or 0)}/{int(budget.get('max_replans') or 0)}"
    )

    fallback_reason = _one_line(trace.get("fallback_reason"), limit=120)
    if fallback_reason:
        lines.append(f"Fallback   {fallback_reason}")
    degradations = [_one_line(item, limit=100) for item in trace.get("degradations") or []]
    for degradation in filter(None, degradations):
        lines.append(f"Degraded   {degradation}")

    effects = [str(effect) for effect in trace.get("effects") or [] if effect]
    if effects:
        lines.append(f"Effects    {', '.join(effects)}")
    return "\n".join(lines)


def _one_line(value: Any, *, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def build_turn_trace_base() -> dict[str, Any]:
    return {
        "mode": "expressive",
        "plan": None,
        "tool_calls": [],
        "evidence_count": 0,
        "budget": {
            "steps_used": 0,
            "replans_used": 0,
            "max_steps": 3,
            "max_replans": 1,
        },
        "effects": [],
        "fallback_reason": None,
        "provider": {
            "name": llm_provider.provider_name(),
            "label": llm_provider.provider_label(),
            "fast_chat_model": llm_provider.fast_chat_model(),
            "heavy_chat_model": llm_provider.heavy_chat_model(),
            "embedding_model": llm_provider.embedding_model(),
        },
        "embedding": embedding_fingerprint(),
        "storage": {
            "runtime_backend": runtime_backend_name(),
            "vector_backend": vector_backend_name(),
        },
        "thought_activation": {},
        "memory": {},
        "skills": {},
        "degradations": [],
    }


def merge_turn_trace(base: dict[str, Any], update: dict[str, Any] | None) -> dict[str, Any]:
    if not update:
        return base
    merged = dict(base)
    for key, value in update.items():
        if key == "effects":
            merged[key] = _merge_effect_kinds(merged.get(key), value)
        elif key == "tool_calls":
            merged[key] = [*list(merged.get(key) or []), *list(value or [])]
        elif key == "budget":
            if value:
                merged[key] = value
        elif key == "mode":
            if value and value != "expressive":
                merged[key] = value
        elif key == "fallback_reason":
            if value or not merged.get(key):
                merged[key] = value
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        elif isinstance(value, list) and isinstance(merged.get(key), list):
            merged[key] = [*merged[key], *value]
        else:
            merged[key] = value
    return merged


def summarize_turn_trace(
    *,
    base_trace: dict[str, Any],
    final_result: dict[str, Any],
    active_skills: list[str],
    resonated_skill: str | None,
    user_memory_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trace = merge_turn_trace(base_trace, final_result.get("turn_trace"))
    trace["thought_activation"] = {
        **trace.get("thought_activation", {}),
        "selected": final_result.get("thought_activation_event"),
    }
    trace["memory"] = {
        **trace.get("memory", {}),
        "profile_slot_count": len((user_memory_context or {}).get("profile_slots") or []),
        "memory_entry_count": len((user_memory_context or {}).get("memory_entries") or []),
    }
    trace["skills"] = {
        **trace.get("skills", {}),
        "active_skills": list(active_skills or []),
        "resonated_skill": resonated_skill,
    }
    return trace


def _merge_effect_kinds(
    existing: Any,
    incoming: Any,
) -> list[str]:
    effect_kinds: list[str] = []
    seen: set[str] = set()
    for effect in [*list(existing or []), *list(incoming or [])]:
        kind = _effect_kind(effect)
        if not kind or kind in seen:
            continue
        effect_kinds.append(kind)
        seen.add(kind)
    return effect_kinds


def _effect_kind(effect: Any) -> str:
    if isinstance(effect, str):
        return effect
    if isinstance(effect, dict):
        return str(effect.get("kind") or "")
    return str(getattr(effect, "kind", "") or "")
