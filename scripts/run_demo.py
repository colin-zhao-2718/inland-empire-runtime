#!/usr/bin/env python3
"""Provider-free demo for governance, planning, and recovery."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.core.nodes.evidence import evaluate_evidence_node  # noqa: E402
from inland_empire.core.nodes.execution import execute_plan_node  # noqa: E402
from inland_empire.core.nodes.planning import validate_plan_node  # noqa: E402
from inland_empire.observability.turn_trace import format_turn_trace  # noqa: E402
from inland_empire.tools.base import Evidence, ExecutionBudget, ToolResult  # noqa: E402
from inland_empire.tools.registry import ToolRegistry  # noqa: E402


@dataclass
class DemoSearchTool:
    fail: bool = False
    name: str = "search_web"
    description: str = "Deterministic offline-demo search fixture"
    input_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.input_schema = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                }
            },
            "required": ["queries"],
            "additionalProperties": False,
        }

    async def __call__(self, arguments: dict[str, Any]) -> ToolResult:
        if self.fail:
            return ToolResult(
                step_id="search_web",
                ok=False,
                summary="Simulated provider timeout",
                retryable=True,
                error_code="TIMEOUT",
            )
        query = arguments["queries"][0]
        return ToolResult(
            step_id="search_web",
            ok=True,
            summary=f"Verified fixture for: {query}",
            evidence=[
                Evidence(
                    source_type="official",
                    title="Official travel advisory (demo fixture)",
                    url="https://example.invalid/advisory",
                    claim="Check current entry rules and local alerts before departure.",
                    confidence=0.95,
                )
            ],
        )


def _plan() -> dict[str, Any]:
    return {
        "goal": "Assess a current travel risk with bounded evidence collection",
        "steps": [
            {
                "id": "official_advisory",
                "tool": "search_web",
                "arguments": {"queries": ["official current travel advisory"]},
                "depends_on": [],
                "purpose": "Collect an authoritative current source",
            },
            {
                "id": "local_alerts",
                "tool": "search_web",
                "arguments": {"queries": ["current local disruption alerts"]},
                "depends_on": [],
                "purpose": "Cross-check operational disruption",
            },
        ],
        "answer_requirements": ["cite sources", "label uncertainty"],
        "stop_condition": "Two current sources or budget exhausted",
    }


async def _investigative_trace(*, fail: bool) -> dict[str, Any]:
    registry = ToolRegistry()
    registry.register(DemoSearchTool(fail=fail))
    plan = _plan()
    validation = validate_plan_node({"investigation_plan": plan}, tool_registry=registry)
    state = {"investigation_plan": plan, "replans_used": 0, **validation}
    execution = await execute_plan_node(
        state,
        tool_registry=registry,
        budget=ExecutionBudget(max_steps=3, max_replans=1, max_parallel_tools=2),
    )
    evidence = evaluate_evidence_node({**state, **execution, "max_replans": 1})
    trace = {
        "mode": "investigative",
        "plan": {"goal": plan["goal"], "steps": plan["steps"]},
        **execution.get("turn_trace", {}),
        "evidence_count": len(execution.get("all_evidence", [])),
        "fallback_reason": evidence.get("replan_reason"),
        "effects": ["persist_messages", "run_memory_pipeline"],
    }
    return trace


async def main() -> None:
    print("\nSCENE 1 — Expressive path (no planner, no tools)")
    print(
        format_turn_trace(
            {
                "mode": "expressive",
                "evidence_count": 0,
                "budget": {"steps_used": 0, "max_steps": 3, "replans_used": 0, "max_replans": 1},
                "effects": ["persist_messages"],
            }
        )
    )

    print("\nSCENE 2 — Investigative path (validated plan, parallel tools)")
    print(format_turn_trace(await _investigative_trace(fail=False)))

    print("\nSCENE 3 — Recovery path (timeout, bounded replan decision)")
    print(format_turn_trace(await _investigative_trace(fail=True)))
    print("Decision    request one replan; after budget exhaustion, return uncertainty")


if __name__ == "__main__":
    asyncio.run(main())
