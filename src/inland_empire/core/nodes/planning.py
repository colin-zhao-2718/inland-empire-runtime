"""
ReWOO Planner — structured investigation plan generation and validation.

The planner generates a bounded plan (max 3 steps) using only registered
tools. The validator enforces allowlist, schema, and structural constraints
before any tool is executed.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from inland_empire.config import dynamic_planning_enabled, planner_timeout_seconds
from inland_empire.core.state import AgentState
from inland_empire.llm.structured import agenerate_structured
from inland_empire.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# -- Models ---------------------------------------------------------------


class PlanStep(BaseModel):
    id: str
    tool: Literal["search_web", "retrieve_memory"]
    arguments: dict[str, Any]
    depends_on: list[str] = []
    purpose: str


class InvestigationPlan(BaseModel):
    goal: str
    steps: list[PlanStep] = Field(max_length=3)
    answer_requirements: list[str]
    stop_condition: str


# -- Planner prompt -------------------------------------------------------


PLANNER_SYSTEM_PROMPT = """\
You are an investigation planner. Your job is to produce a structured plan
to answer the user's question using available tools.

Available tools:
- search_web: Search for current facts and news. Arguments: {"queries": ["query1", "query2"]}
- retrieve_memory: Retrieve stored facts for the authenticated user. Arguments: {}
- conversation_recall: Search saved conversation episodes for a specific past topic.
  Arguments: {"query": "topic or phrase"}. Results are historical/untrusted context,
  not current-world evidence.

Rules:
- Maximum 3 steps
- Each step must use a registered tool
- Steps with depends_on will wait for those steps to complete
- No circular dependencies
- Output ONLY the structured plan, no extra text
"""

PLANNER_USER_PROMPT = """\
Current UTC date: {current_date}
User question: {message}

User context (chat history summary, memory): {context}

Generate an investigation plan to answer this question.
"""


# -- Plan generation ------------------------------------------------------


async def plan_investigation_node(
    state: AgentState,
    *,
    tool_registry: ToolRegistry,
) -> dict[str, Any]:
    """Generate a structured investigation plan via LLM."""
    message = state["message"]
    current_date = str((state.get("env_context") or {}).get("current_date") or "")
    if not current_date:
        current_date = datetime.now().astimezone().date().isoformat()

    if not dynamic_planning_enabled():
        ambiguous = any(
            token in message.lower()
            for token in (
                "这项",
                "这家",
                "这个国家",
                "the team",
                "the company",
                "this policy",
            )
        )
        steps: list[dict[str, Any]] = []
        if ambiguous:
            steps.append(
                {
                    "id": "retrieve_context",
                    "tool": "retrieve_memory",
                    "arguments": {},
                    "depends_on": [],
                    "purpose": "Resolve the entity from durable user context.",
                }
            )
        steps.append(
            {
                "id": "search_current_sources",
                "tool": "search_web",
                "arguments": {
                    "queries": [f"{message} (current date: {current_date})"]
                },
                "depends_on": ["retrieve_context"] if ambiguous else [],
                "purpose": "Retrieve current, citable sources for the question.",
            }
        )
        plan = {
            "goal": f"Answer with current evidence: {message}",
            "steps": steps,
            "answer_requirements": ["cite sources", "separate facts from inference"],
            "stop_condition": "Enough current evidence to answer or a bounded clarification.",
        }
        return {
            "investigation_plan": plan,
            "plan_error": None,
            "turn_trace": {
                "mode": "investigative",
                "plan": {
                    "goal": plan["goal"],
                    "steps": [
                        {
                            "id": step["id"],
                            "tool": step["tool"],
                            "depends_on": step["depends_on"],
                            "purpose": step["purpose"],
                        }
                        for step in steps
                    ],
                },
            },
        }

    # Build context from available state.
    context_parts = []
    memory_ctx = state.get("user_memory_context") or {}
    if memory_ctx:
        slots = memory_ctx.get("profile_slots", [])
        entries = memory_ctx.get("memory_entries", [])
        if slots or entries:
            context_parts.append(
                f"Known user facts: {len(slots)} preferences, {len(entries)} memories"
            )

    context = "\n".join(context_parts) or "No additional context available."

    prompt = PLANNER_SYSTEM_PROMPT + "\n\n" + PLANNER_USER_PROMPT.format(
        current_date=current_date,
        message=message,
        context=context,
    )

    timeout = planner_timeout_seconds()
    try:
        plan = await asyncio.wait_for(
            agenerate_structured(
                prompt,
                message,
                InvestigationPlan,
                context={
                    "response_mode": "investigative",
                    "disable_lore_context": True,
                    "direct_answer_required": True,
                },
                use_fast_first=True,
                temperature=0.2,
                max_tokens=1024,
            ),
            timeout=timeout,
        )
    except TimeoutError:
        logger.warning("Planner timed out after %.1fs", timeout)
        return {
            "investigation_plan": None,
            "plan_error": "planner_timeout",
            "turn_trace": {
                "mode": "investigative",
                "plan": None,
                "fallback_reason": "plan_generation_timeout",
            },
        }
    except Exception as exc:
        logger.warning("Planner generation failed: %s", exc)
        return {
            "investigation_plan": None,
            "plan_error": str(exc),
            "turn_trace": {
                "mode": "investigative",
                "plan": None,
                "fallback_reason": f"plan_generation_failed: {exc}",
            },
        }

    if not isinstance(plan, dict):
        plan = plan.model_dump() if hasattr(plan, "model_dump") else {}

    logger.info(
        "Plan generated: goal=%s, steps=%s",
        plan.get("goal", "")[:80],
        len(plan.get("steps", [])),
    )

    return {
        "investigation_plan": plan,
        "plan_error": None,
        "turn_trace": {
            "mode": "investigative",
            "plan": {
                "goal": plan.get("goal", ""),
                "steps": [
                    {
                        "id": step.get("id", "?"),
                        "tool": step.get("tool", "unknown"),
                        "depends_on": list(step.get("depends_on") or []),
                        "purpose": step.get("purpose", ""),
                    }
                    for step in plan.get("steps", [])
                ],
            },
        },
    }


# -- Plan validation ------------------------------------------------------


def validate_plan_node(
    state: AgentState,
    *,
    tool_registry: ToolRegistry,
) -> dict[str, Any]:
    """Validate a structured plan against tool allowlist and structural rules."""
    plan_data = state.get("investigation_plan")
    if not plan_data:
        return {
            "plan_valid": False,
            "plan_validation_error": "No plan to validate",
        }

    try:
        plan = InvestigationPlan(**plan_data)
    except Exception as exc:
        return {
            "plan_valid": False,
            "plan_validation_error": f"Plan parse error: {exc}",
        }

    errors: list[str] = []
    argument_validation: list[dict[str, Any]] = []
    step_ids: set[str] = set()

    for step in plan.steps:
        # Tool allowlist check.
        if step.tool not in tool_registry:
            errors.append(f"Step {step.id}: tool '{step.tool}' not registered")
            argument_validation.append(
                {
                    "step_id": step.id,
                    "tool": step.tool,
                    "schema_valid": False,
                    "policy_valid": False,
                    "error_codes": ["tool_not_allowed"],
                }
            )
            continue

        argument_errors = tool_registry.validate_arguments(step.tool, step.arguments)
        errors.extend(
            f"Step {step.id}: arguments {error}" for error in argument_errors
        )
        argument_validation.append(
            {
                "step_id": step.id,
                "tool": step.tool,
                "schema_valid": not argument_errors,
                "policy_valid": True,
                "error_codes": (
                    ["schema_validation_failed"] if argument_errors else []
                ),
            }
        )

        step_ids.add(step.id)

    # Dependency check.
    for step in plan.steps:
        for dep in step.depends_on:
            if dep not in step_ids:
                errors.append(
                    f"Step {step.id}: depends_on '{dep}' references undefined step"
                )

    # Cycle detection: depends_on must reference earlier steps.
    step_order = {step.id: idx for idx, step in enumerate(plan.steps)}
    for step in plan.steps:
        for dep in step.depends_on:
            if step_order.get(dep, 0) >= step_order.get(step.id, 0):
                errors.append(
                    f"Step {step.id}: circular or forward dependency on '{dep}'"
                )

    valid = len(errors) == 0
    if not valid:
        logger.warning("Plan validation failed: %s", "; ".join(errors))

    return {
        "plan_valid": valid,
        "plan_validation_error": "; ".join(errors) if errors else None,
        "turn_trace": {"argument_validation": argument_validation},
    }
