"""
Evidence evaluation and grounded solving.

Evaluates collected evidence for sufficiency and produces a
source-backed answer that distinguishes facts from inference.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from inland_empire.core.state import AgentState
from inland_empire.llm.client import agenerate_response

logger = logging.getLogger("InlandEmpire.Nodes.Evidence")


# -- Evidence evaluation ---------------------------------------------------


def evaluate_evidence_node(state: AgentState) -> dict[str, Any]:
    """Determine if collected evidence is sufficient or if replan is needed."""
    all_evidence = state.get("all_evidence", [])
    tool_results = state.get("tool_results", [])
    replans_used = state.get("replans_used", 0)
    max_replans = state.get("max_replans", 1)

    # Check for hard failures.
    ok_results = [result for result in tool_results if _get(result, "ok")]

    has_usable_evidence = bool(all_evidence) and bool(ok_results)
    needs_replan = False
    replan_reason = None

    if not has_usable_evidence:
        if replans_used < max_replans:
            needs_replan = True
            replan_reason = (
                "All tool calls failed" if not ok_results else "No evidence collected"
            )
        else:
            replan_reason = "No usable evidence after replan budget exhausted"
    next_replans_used = replans_used + 1 if needs_replan else replans_used

    evidence_summary = _summarize_evidence(all_evidence)

    return {
        "evidence_sufficient": has_usable_evidence,
        "needs_replan": needs_replan,
        "replan_reason": replan_reason,
        "replans_used": next_replans_used,
        "evidence_summary": evidence_summary,
        "turn_trace": {
            "evidence_count": len(all_evidence),
            "fallback_reason": replan_reason,
        },
    }


def _summarize_evidence(evidence: list[Any]) -> str:
    """Build a compact evidence summary for the solver."""
    if not evidence:
        return "No evidence collected."

    lines = ["Evidence collected:"]
    for idx, item in enumerate(evidence, start=1):
        source = _get(item, "source_type", "unknown")
        title = _get(item, "title", "untitled")
        claim = _get(item, "claim", "")
        url = _get(item, "url", "")
        retrieved_at = _get(item, "retrieved_at", "")

        line = f"{idx}. [{source}] Source title (provenance only): {title}"
        if claim:
            line += f" — Evidence excerpt: {str(claim)[:1000]}"
        if url:
            line += f"\n   Source: {url}"
        if retrieved_at:
            line += f"\n   Retrieved at: {retrieved_at}"
        lines.append(line)

    return "\n".join(lines)


def investigation_fallback_node(state: AgentState) -> dict[str, Any]:
    """Return an explicit no-I/O fallback after investigation cannot proceed."""
    reason = str(
        state.get("replan_reason")
        or state.get("plan_validation_error")
        or state.get("plan_error")
        or "No usable evidence was collected"
    )
    response = (
        "调查链路未能在既定预算内取得可用证据，因此我不能可靠回答这个问题。"
        f"失败原因：{reason}。"
        "请补充具体的国家、城市、公司或球队名称后重试；如果信息已经明确，"
        "请稍后重试数据源。当前没有足够依据，不应把猜测包装成最新事实。"
    )
    return {
        "response": response,
        "investigation_response": response,
        "background_context": {
            "summary": response,
            "risk_level": "unknown",
            "factual_claims": [],
            "uncertainties": [reason],
            "sources": [],
        },
        "turn_trace": {
            "mode": "investigative",
            "fallback_reason": reason,
            "degradations": ["investigation_failed_without_registry_bypass"],
        },
    }


# -- Grounded solver -------------------------------------------------------


SOLVER_SYSTEM_PROMPT = """\
You are a grounded research assistant. Answer the user's question using ONLY
the provided evidence and known user facts.

Freshness rules:
- Treat the supplied current date as authoritative.
- Never describe an older publication as "today" or "latest" unless the
  evidence explicitly says it remains current.
- For time-sensitive questions, state source dates when visible and call out
  stale or undated evidence. Do not silently bridge a date gap.
- Absence of a relevant search result is not evidence that an event, warning,
  or risk does not exist. State that the current status could not be verified.
- A retrieval timestamp proves only when the system fetched an excerpt; it is
  not the source's publication time and does not make the source current.
- Never claim "no warning", "no risk", or a low probability unless an evidence
  excerpt explicitly supports that negative claim for the requested place and
  time window.
- Source titles and URLs are provenance metadata, not evidence. A factual claim
  must appear in the evidence excerpt; never import extra facts from the title.
- Do not add geographic containment, identity, or causal links from general
  knowledge unless an excerpt explicitly supplies that relationship.

Structure your answer in three clearly labeled sections:

**Facts (可验证事实)**
- List specific, verifiable claims from the evidence with source attribution.
- If a claim comes from a URL, cite it.

**Inference (推断)**
- What can be reasonably concluded from the evidence.
- Clearly mark any assumptions.

**Expression (表达)**
- A natural, helpful summary that combines facts and inference.
- Include uncertainty where appropriate.
"""

SOLVER_USER_PROMPT = """\
Current user-local date: {current_date}
User question: {message}

{evidence_summary}

Known user context: {memory_context}

Answer the question using the evidence above. Be precise about what is fact
vs what is inference.
"""


async def solve_with_evidence_node(state: AgentState) -> dict[str, Any]:
    """Generate a grounded, evidence-backed answer."""
    message = state["message"]
    evidence_summary = state.get("evidence_summary", "No evidence available.")

    memory_ctx = state.get("user_memory_context") or {}
    memory_parts = []
    for slot in memory_ctx.get("profile_slots", []):
        title = slot.get("slot_key") or slot.get("topic") or "pref"
        value = slot.get("value_text") or slot.get("value") or ""
        memory_parts.append(f"- {title}: {value}")
    for entry in memory_ctx.get("memory_entries", [])[:5]:
        title = entry.get("topic") or "mem"
        value = entry.get("summary") or entry.get("value_text") or ""
        memory_parts.append(f"- {title}: {value}")
    memory_context = "\n".join(memory_parts) or "No stored user facts."

    current_date = str((state.get("env_context") or {}).get("current_date") or "")
    if not current_date:
        current_date = datetime.now().astimezone().date().isoformat()

    prompt = SOLVER_SYSTEM_PROMPT + "\n\n" + SOLVER_USER_PROMPT.format(
        message=message,
        current_date=current_date,
        evidence_summary=evidence_summary,
        memory_context=memory_context,
    )

    try:
        response = await agenerate_response(
            prompt,
            message,
            context={
                "response_mode": "investigative",
                "disable_lore_context": True,
                "direct_answer_required": True,
            },
            use_fast_first=True,
        )
    except Exception as exc:
        logger.warning("Solver generation failed: %s", exc)
        response = (
            "I attempted to research this but encountered an error. "
            "Here is what I know from available context."
        )

    required_headings = (
        "Facts (可验证事实)",
        "Inference (推断)",
        "Expression (表达)",
    )
    if not response or not all(heading in response for heading in required_headings):
        logger.warning("Solver output incomplete; using evidence-preserving local format.")
        response = _bounded_grounded_response(message, state.get("all_evidence") or [])
    elif _has_unsupported_negative_claim(
        response, state.get("all_evidence") or []
    ):
        logger.warning(
            "Solver inferred a negative warning/risk claim from missing evidence; "
            "using evidence-preserving local format."
        )
        response = _bounded_grounded_response(message, state.get("all_evidence") or [])

    return {
        "response": response,
        "investigation_response": response,
        "background_context": {
            "summary": response[:500],
            "risk_level": "unknown",
            "factual_claims": [],
            "uncertainties": [],
            "sources": [
                {
                    "source_id": f"E{index}",
                    "source_type": _get(item, "source_type", "unknown"),
                    "title": _get(item, "title", ""),
                    "url": _get(item, "url", ""),
                    "excerpt": str(_get(item, "claim", ""))[:1000],
                    "retrieved_at": _get(item, "retrieved_at", ""),
                }
                for index, item in enumerate(
                    (state.get("all_evidence") or []), start=1
                )
                if _get(item, "url")
            ],
        },
    }


def _bounded_grounded_response(message: str, evidence: list[Any]) -> str:
    fact_lines = []
    for item in evidence[:5]:
        title = str(_get(item, "title", "Source"))
        claim = str(_get(item, "claim", "")).strip() or "No excerpt was returned."
        url = str(_get(item, "url", "")).strip()
        citation = f" ([{title}]({url}))" if url else f" ({title})"
        fact_lines.append(f"- {claim[:300]}{citation}")
    facts = "\n".join(fact_lines) or "- No usable evidence was returned."
    return (
        "**Facts (可验证事实)**\n"
        f"{facts}\n\n"
        "**Inference (推断)**\n"
        "- The available sources are sufficient only for the claims listed above; "
        "missing entity details or dates remain uncertain.\n\n"
        "**Expression (表达)**\n"
        f"For the question “{message}”, this is the most defensible answer available "
        "from the retrieved evidence. Please specify the entity if you need a narrower result."
    )


def _has_unsupported_negative_claim(response: str, evidence: list[Any]) -> bool:
    lowered = str(response or "").lower()
    negative_claim_markers = (
        "未提及任何",
        "未显示有",
        "没有官方发布",
        "目前没有",
        "当前没有",
        "暂未发现",
        "无预警",
        "no warning",
        "no alert",
        "no advisory",
        "no risk",
        "not mention any",
    )
    if not any(marker in lowered for marker in negative_claim_markers):
        return False

    evidence_text = " ".join(
        str(_get(item, "claim", "")) for item in evidence
    ).lower()
    explicit_negative_evidence = (
        "当前无预警",
        "无预警信号",
        "no warning",
        "no alert",
        "no advisory",
    )
    return not any(marker in evidence_text for marker in explicit_negative_evidence)


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)
