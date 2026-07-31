"""
Tool protocol — registry, schema, budget, and result contracts.

Every tool MUST be registered before it can be called by any graph node
or planner. The registry owns allowlist enforcement and schema validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ExecutionBudget:
    max_steps: int = 3
    max_replans: int = 1
    max_parallel_tools: int = 2
    deadline_seconds: float = 20.0


@dataclass
class Evidence:
    source_type: str
    title: str
    url: str | None = None
    claim: str = ""
    retrieved_at: str = ""
    confidence: float | None = None


@dataclass
class ToolResult:
    step_id: str
    ok: bool
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    retryable: bool = False
    error_code: str | None = None


class Tool(Protocol):
    """Protocol for a registered tool."""

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema for arguments

    async def __call__(self, arguments: dict[str, Any]) -> ToolResult:
        ...
