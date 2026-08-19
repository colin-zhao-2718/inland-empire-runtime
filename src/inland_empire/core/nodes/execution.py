"""
Execution Harness — deterministic tool execution controller.

Validates, schedules, and executes plan steps with budget enforcement,
evidence collection, and retryability detection. No LLM calls.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from typing import Any

from inland_empire.core.state import AgentState
from inland_empire.tools.base import Evidence, ExecutionBudget, ToolResult
from inland_empire.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


async def execute_plan_node(
    state: AgentState,
    *,
    tool_registry: ToolRegistry,
    budget: ExecutionBudget | None = None,
) -> dict[str, Any]:
    """Execute a validated plan, respecting dependencies and budget."""
    if budget is None:
        budget = ExecutionBudget()

    plan_data = state.get("investigation_plan")
    plan_valid = state.get("plan_valid")

    if not plan_data or not plan_valid:
        return {
            "tool_results": [],
            "all_evidence": [],
            "execution_error": "No valid plan to execute",
        }

    steps = plan_data.get("steps", [])
    results: dict[str, ToolResult] = {}
    all_evidence: list[Evidence] = []
    tool_calls_trace: list[dict[str, Any]] = []
    dynamic_recalls: list[dict[str, Any]] = []
    deadline = time.monotonic() + budget.deadline_seconds

    # Execute steps in order, respecting dependencies.
    step_order = _topological_order(steps, budget, deadline)

    if step_order is None:
        return {
            "tool_results": [result for result in results.values()],
            "all_evidence": all_evidence,
            "execution_error": "budget_exceeded_or_timeout",
            "needs_replan": True,
        }

    for batch in step_order:
        if time.monotonic() > deadline:
            break

        # Run independent steps in parallel, within the parallel budget.
        batch_results = await _execute_batch(batch, tool_registry, budget, deadline)
        for tool_result in batch_results:
            results[tool_result.step_id] = tool_result
            all_evidence.extend(tool_result.evidence)
            tool_calls_trace.append(
                {
                    "step_id": tool_result.step_id,
                    "tool": next(
                        (step.get("tool") for step in steps if step.get("id") == tool_result.step_id),
                        "unknown",
                    ),
                    "status": "ok" if tool_result.ok else "failed",
                    "summary": tool_result.summary[:200],
                    "evidence_count": len(tool_result.evidence),
                }
            )
            step_tool = next(
                (step.get("tool") for step in steps if step.get("id") == tool_result.step_id),
                "unknown",
            )
            if step_tool == "conversation_recall":
                dynamic_recalls.append(
                    {
                        "step_id": tool_result.step_id,
                        "status": "ok" if tool_result.ok else "failed",
                        "evidence_count": len(tool_result.evidence),
                        "error_code": tool_result.error_code,
                    }
                )

    return {
        "tool_results": [result for result in results.values()],
        "all_evidence": all_evidence,
        "execution_error": None,
        "needs_replan": False,
        "turn_trace": {
            "tool_calls": tool_calls_trace,
            "evidence_count": len(all_evidence),
            "budget": {
                "steps_used": len(results),
                "replans_used": state.get("replans_used", 0),
                "max_steps": budget.max_steps,
                "max_replans": budget.max_replans,
            },
            "memory": {"dynamic_recalls": dynamic_recalls},
        },
    }


def _topological_order(
    steps: list[dict],
    budget: ExecutionBudget,
    deadline: float,
) -> list[list[dict]] | None:
    """Group steps into batches by dependency level. Returns None if budget exceeded."""
    remaining = list(steps)
    batches: list[list[dict]] = []
    completed_ids: set[str] = set()
    scheduled_count = 0

    while remaining and scheduled_count < budget.max_steps:
        if time.monotonic() > deadline:
            return None

        ready = [
            step
            for step in remaining
            if all(dep in completed_ids for dep in step.get("depends_on", []))
        ]
        if not ready:
            # Circular or missing dependency — validation should catch this first.
            break

        available_slots = budget.max_steps - scheduled_count
        batch = ready[: min(budget.max_parallel_tools, available_slots)]
        if not batch:
            break
        batches.append(batch)
        scheduled_count += len(batch)
        for step in batch:
            completed_ids.add(step["id"])
        remaining = [
            candidate for candidate in remaining if candidate["id"] not in completed_ids
        ]

    return batches


async def _execute_batch(
    batch: list[dict],
    registry: ToolRegistry,
    budget: ExecutionBudget,
    deadline: float,
) -> list[ToolResult]:
    """Execute a batch of independent steps in parallel."""

    async def run_step(step: dict) -> ToolResult:
        if time.monotonic() > deadline:
            return ToolResult(
                step_id=step["id"],
                ok=False,
                summary="Deadline exceeded",
                retryable=True,
                error_code="TIMEOUT",
            )
        tool_name = step["tool"]
        try:
            tool = registry.get(tool_name)
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise TimeoutError
            tool_result = await asyncio.wait_for(
                tool(step.get("arguments", {})),
                timeout=remaining_seconds,
            )
            return replace(tool_result, step_id=step["id"])
        except TimeoutError:
            return ToolResult(
                step_id=step["id"],
                ok=False,
                summary="Deadline exceeded",
                retryable=True,
                error_code="TIMEOUT",
            )
        except KeyError:
            return ToolResult(
                step_id=step["id"],
                ok=False,
                summary=f"Tool '{tool_name}' not registered",
                error_code="TOOL_NOT_FOUND",
            )
        except Exception as exc:
            return ToolResult(
                step_id=step["id"],
                ok=False,
                summary=f"Tool execution failed: {exc}",
                retryable=True,
                error_code="TOOL_ERROR",
            )

    tasks = [run_step(step) for step in batch]
    return await asyncio.gather(*tasks)
