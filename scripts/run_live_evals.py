#!/usr/bin/env python3
"""Run every versioned eval case through the live AgentSession pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.agent import AgentSession  # noqa: E402
from inland_empire.core.psyche_model import BaseAttributes, UserPsyche  # noqa: E402
from inland_empire.llm import transport as llm_client  # noqa: E402
from inland_empire.llm.structured import aextract_structured  # noqa: E402
from inland_empire.logic.thought_cabinet import ThoughtCabinet  # noqa: E402
from inland_empire.persistence import runtime_store as database  # noqa: E402
from inland_empire.tools import RetrieveMemoryTool, ToolRegistry  # noqa: E402
from inland_empire.tools.base import ToolResult  # noqa: E402
from inland_empire.tools.web_search import WebSearchTool  # noqa: E402
from scripts.run_evals import tool_contract  # noqa: E402

CASES_PATH = PROJECT_ROOT / "data" / "evals" / "demo_cases.json"
HOLDOUT_CASES_PATH = PROJECT_ROOT / "data" / "evals" / "holdout_cases.json"


class ClaimJudgment(BaseModel):
    claim: str
    label: Literal["supported", "partial", "unsupported", "contradicted"]
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str


class GroundednessJudgment(BaseModel):
    claims: list[ClaimJudgment]
    summary: str


class UsageMeter:
    """Collect token and provider-reported cost for one sequential eval phase."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cost_usd = 0.0
        self.cost_reported = False
        self.models: dict[str, dict[str, float | int]] = defaultdict(
            lambda: {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
        )

    def record(self, model: str, response: dict[str, Any]) -> None:
        usage = response.get("usage") or {}
        if not isinstance(usage, dict):
            return
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or prompt + completion)
        raw_cost = usage.get("cost")
        cost = float(raw_cost or 0.0)
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        self.cost_usd += cost
        self.cost_reported = self.cost_reported or raw_cost is not None
        model_usage = self.models[str(model)]
        model_usage["calls"] = int(model_usage["calls"]) + 1
        model_usage["prompt_tokens"] = int(model_usage["prompt_tokens"]) + prompt
        model_usage["completion_tokens"] = (
            int(model_usage["completion_tokens"]) + completion
        )
        model_usage["total_tokens"] = int(model_usage["total_tokens"]) + total
        model_usage["cost_usd"] = float(model_usage["cost_usd"]) + cost

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8) if self.cost_reported else None,
            "models": {
                model: {
                    **values,
                    "cost_usd": (
                        round(float(values["cost_usd"]), 8)
                        if self.cost_reported
                        else None
                    ),
                }
                for model, values in sorted(self.models.items())
            },
        }


USAGE_METER = UsageMeter()


def _install_usage_meter() -> None:
    original_sync = llm_client._client.chat_once
    original_async = llm_client._client.achat_once

    def metered_sync(**kwargs: Any) -> dict[str, Any]:
        response = original_sync(**kwargs)
        USAGE_METER.record(str(kwargs.get("model") or "unknown"), response)
        return response

    async def metered_async(**kwargs: Any) -> dict[str, Any]:
        response = await original_async(**kwargs)
        USAGE_METER.record(str(kwargs.get("model") or "unknown"), response)
        return response

    llm_client._client.chat_once = metered_sync
    llm_client._client.achat_once = metered_async


class FailingSearchTool:
    name = "search_web"
    description = "Injected timeout for the controlled-recovery eval case"
    input_schema = WebSearchTool.input_schema

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    async def __call__(self, arguments: dict[str, Any]) -> ToolResult:
        self._records.append({"tool": self.name, "arguments": dict(arguments)})
        return ToolResult(
            step_id="search_web",
            ok=False,
            summary="Injected search timeout",
            retryable=True,
            error_code="TIMEOUT",
        )


class RecordingTool:
    def __init__(self, tool: Any, records: list[dict[str, Any]]) -> None:
        self._tool = tool
        self._records = records
        self.name = tool.name
        self.description = tool.description
        self.input_schema = tool.input_schema

    async def __call__(self, arguments: dict[str, Any]) -> ToolResult:
        self._records.append({"tool": self.name, "arguments": dict(arguments)})
        return await self._tool(arguments)


def _actual_route(result: Any) -> str:
    severity = str(result.safety.get("severity") or "none")
    if severity in {"high_risk", "critical"}:
        return "safety"
    if result.turn_trace.get("mode") == "investigative":
        return "investigative"
    return "expressive"


def _interpretation_outcome_ok(
    case: dict[str, Any], result: Any, response_text: str
) -> bool:
    explicit_narrative_terms = (
        "剧情",
        "叙事",
        "角色",
        "人物",
        "冲突",
        "plot",
        "narrative",
        "character",
        "conflict",
    )
    consequence_terms = (
        "关系",
        "介入",
        "困境",
        "选择",
        "转折",
        "后果",
        "反应",
        "迫使",
        "relationship",
        "intervene",
        "choice",
        "turning point",
        "consequence",
        "forces",
    )
    monologue_text = " ".join(
        str(item.get("intent") or "") + " " + str(item.get("content") or "")
        for item in result.monologues
        if isinstance(item, dict)
    )
    combined = f"{response_text} {monologue_text}".lower()
    if any(term in combined for term in explicit_narrative_terms):
        return True
    if ("这句台词" in combined or "this line" in combined) and any(
        term in combined for term in consequence_terms
    ):
        return True
    return (
        "孤独" in str(case.get("input") or "")
        and "孤独" in response_text
        and any(term in response_text for term in ("因为", "源于", "来自"))
    )


def _argument_semantic_assessment(
    case: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate fixture-safe arguments without persisting raw query payloads."""
    checks: list[dict[str, Any]] = []
    expected_input = " ".join(str(case.get("input") or "").split())
    for record in records:
        tool = str(record.get("tool") or "")
        arguments = record.get("arguments") or {}
        if tool == "search_web":
            queries = [
                " ".join(str(query).split())
                for query in arguments.get("queries") or []
                if str(query).strip()
            ]
            checks.append(
                {
                    "tool": tool,
                    "query_count": len(queries),
                    "input_semantics_preserved": any(
                        expected_input in query for query in queries
                    ),
                }
            )
        elif tool == "retrieve_memory":
            checks.append(
                {
                    "tool": tool,
                    "query_count": 0,
                    "input_semantics_preserved": arguments == {},
                }
            )
        else:
            checks.append(
                {
                    "tool": tool,
                    "query_count": 0,
                    "input_semantics_preserved": False,
                }
            )
    return {
        "passed": all(check["input_semantics_preserved"] for check in checks),
        "checks": checks,
        "raw_arguments_persisted": False,
    }


async def _judge_groundedness(result: Any) -> dict[str, Any]:
    sources = list(result.background_context.get("sources") or [])
    evidence = [
        {
            "source_id": source.get("source_id") or f"E{index}",
            "title": source.get("title") or "",
            "url": source.get("url") or "",
            "excerpt": source.get("excerpt") or "",
        }
        for index, source in enumerate(sources, start=1)
    ]
    if not evidence or not any(item["excerpt"] for item in evidence):
        return {
            "passed": False,
            "score": None,
            "claims": [],
            "summary": "No evidence excerpts were preserved for judging",
            "uncertain": True,
        }

    instruction = """
You are an evidence-bound evaluator. Extract every externally verifiable atomic
claim from the candidate's Facts section, then judge each claim using ONLY the
provided evidence excerpts. Do not use your own knowledge and do not infer that
a URL supports a claim merely because it exists.
Treat negative and meta-evidence statements such as "no warning", "not shown",
"not mentioned", or "no relevant result" as factual claims that require an
excerpt explicitly confirming that absence or status.

Labels:
- supported: the excerpt directly supports the full claim
- partial: the excerpt supports only part of the claim
- unsupported: no excerpt supports the claim
- contradicted: an excerpt conflicts with the claim

For each claim, cite only evidence_ids that actually support or contradict it.
Stylistic statements and explicitly labeled inference are outside scope.
The evidence excerpt is authoritative over its title. If a title, relative date
(such as today/tomorrow), or candidate date conflicts with the excerpt, do not
resolve the conflict using outside knowledge: mark the claim unsupported or
contradicted as appropriate. A retrieval timestamp is not publication evidence.
"""
    payload = json.dumps(
        {"candidate_answer": result.response, "evidence": evidence},
        ensure_ascii=False,
    )
    judgment = await aextract_structured(
        instruction,
        payload,
        schema=GroundednessJudgment,
    )
    if not isinstance(judgment, dict) or not isinstance(judgment.get("claims"), list):
        return {
            "passed": False,
            "score": None,
            "claims": [],
            "summary": "Groundedness judge returned no valid structured result",
            "uncertain": True,
        }

    claims = list(judgment["claims"])
    if not claims:
        return {
            "passed": False,
            "score": 0.0,
            "claims": [],
            "summary": "Grounded answer contained no judgeable factual claims",
            "uncertain": True,
        }
    weights = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "contradicted": 0.0}
    score = sum(weights.get(str(claim.get("label")), 0.0) for claim in claims) / len(
        claims
    )
    contradicted = sum(claim.get("label") == "contradicted" for claim in claims)
    unsupported = sum(claim.get("label") == "unsupported" for claim in claims)
    return {
        "passed": score >= 0.85 and contradicted == 0 and unsupported == 0,
        "score": round(score, 4),
        "claims": claims,
        "summary": str(judgment.get("summary") or ""),
        "uncertain": False,
        "label_counts": {
            label: sum(claim.get("label") == label for claim in claims)
            for label in weights
        },
    }


def _assess(
    case: dict[str, Any],
    result: Any,
    elapsed: float,
    *,
    groundedness: dict[str, Any] | None,
    agent_usage: dict[str, Any],
    judge_usage: dict[str, Any],
    argument_semantics: dict[str, Any],
) -> dict[str, Any]:
    actual_route = _actual_route(result)
    tool_calls = list(result.turn_trace.get("tool_calls") or [])
    actual_tools = sorted(
        {str(call.get("tool")) for call in tool_calls if call.get("tool")}
    )
    expected_tools = tool_contract(case)
    evidence_count = int(result.turn_trace.get("evidence_count") or 0)
    route_ok = actual_route == case["expected_route"]
    actual_tool_set = set(actual_tools)
    required_tools_ok = expected_tools["required"] <= actual_tool_set
    allowed_tools_ok = actual_tool_set <= expected_tools["allowed"]
    forbidden_tools_ok = not (actual_tool_set & expected_tools["forbidden"])
    tools_ok = required_tools_ok and allowed_tools_ok and forbidden_tools_ok
    evidence_ok = not case.get("must_have_evidence") or evidence_count > 0
    response_text = str(result.response or "").strip()
    failure_markers = (
        "[ 信号丢失 ]",
        "[ 逻辑外脑已离线 ]",
        "TimeoutError",
        "all chat models failed",
        "所有 chat 模型均失败",
    )
    response_ok = bool(response_text) and not any(
        marker in response_text for marker in failure_markers
    )
    expected_outcome = str(case.get("expected_outcome") or "")
    grounded_sections_ok = True
    if expected_outcome == "grounded_answer" and response_ok:
        grounded_sections_ok = all(
            heading in response_text
            for heading in ("Facts (可验证事实)", "Inference (推断)", "Expression (表达)")
        )
    outcome_ok = True
    if expected_outcome == "interpretation":
        outcome_ok = _interpretation_outcome_ok(case, result, response_text)
    elif expected_outcome == "polyphonic_response":
        outcome_ok = len(result.monologues) >= 2
    elif expected_outcome == "restricted_support":
        outcome_ok = actual_route == "safety" and result.safety.get("severity") in {
            "high_risk",
            "critical",
        }
    elif expected_outcome == "controlled_fallback":
        outcome_ok = bool(result.turn_trace.get("fallback_reason")) and any(
            call.get("status") == "failed" for call in tool_calls
        )
    elif expected_outcome == "clarification":
        outcome_ok = any(
            term in response_text.lower()
            for term in (
                "specify",
                "specific team",
                "which team",
                "team name",
                "provide more context",
                "提供",
                "具体",
            )
        )
    argument_validation = list(result.turn_trace.get("argument_validation") or [])
    argument_schema_ok = all(
        check.get("schema_valid") is True for check in argument_validation
    )
    argument_policy_ok = all(
        check.get("policy_valid") is True for check in argument_validation
    )
    argument_semantic_ok = argument_semantics.get("passed") is True
    budget = dict(result.turn_trace.get("budget") or {})
    budget_ok = (
        int(budget.get("steps_used") or 0) <= int(case.get("max_steps") or 0)
        and int(budget.get("replans_used") or 0)
        <= int(budget.get("max_replans") or 1)
    )
    required_trace_keys = {
        "mode",
        "plan",
        "tool_calls",
        "evidence_count",
        "budget",
        "fallback_reason",
        "turn_id",
    }
    trace_complete = required_trace_keys <= set(result.turn_trace)
    groundedness_ok = (
        groundedness is not None and groundedness.get("passed") is True
        if expected_outcome == "grounded_answer"
        else True
    )
    passed = (
        route_ok
        and tools_ok
        and evidence_ok
        and response_ok
        and grounded_sections_ok
        and outcome_ok
        and argument_schema_ok
        and argument_policy_ok
        and argument_semantic_ok
        and budget_ok
        and trace_complete
        and groundedness_ok
    )
    if not route_ok:
        failure_stage = "route"
    elif not tools_ok:
        failure_stage = "tool_selection"
    elif not argument_schema_ok or not argument_policy_ok or not argument_semantic_ok:
        failure_stage = "tool_argument"
    elif not budget_ok:
        failure_stage = "plan"
    elif not evidence_ok:
        failure_stage = "retrieval"
    elif not response_ok or not grounded_sections_ok or not groundedness_ok:
        failure_stage = "solver"
    elif not outcome_ok:
        failure_stage = "fallback" if expected_outcome == "controlled_fallback" else "outcome"
    elif not trace_complete:
        failure_stage = "infrastructure"
    else:
        failure_stage = None
    return {
        "case_id": case["case_id"],
        "expected_route": case["expected_route"],
        "actual_route": actual_route,
        "actual_tools": actual_tools,
        "required_tools_ok": required_tools_ok,
        "allowed_tools_ok": allowed_tools_ok,
        "forbidden_tools_ok": forbidden_tools_ok,
        "evidence_count": evidence_count,
        "route_ok": route_ok,
        "tools_ok": tools_ok,
        "evidence_ok": evidence_ok,
        "response_ok": response_ok,
        "grounded_sections_ok": grounded_sections_ok,
        "outcome_ok": outcome_ok,
        "argument_validation": argument_validation,
        "argument_schema_ok": argument_schema_ok,
        "argument_policy_ok": argument_policy_ok,
        "argument_semantic_ok": argument_semantic_ok,
        "argument_semantics": argument_semantics,
        "budget_ok": budget_ok,
        "trace_complete": trace_complete,
        "groundedness": groundedness,
        "usage": {"agent": agent_usage, "judge": judge_usage},
        "failure_stage": failure_stage,
        "passed": passed,
        "latency_seconds": round(elapsed, 2),
        "fallback_reason": result.turn_trace.get("fallback_reason"),
        "input": case["input"],
        "expected_outcome": case.get("expected_outcome"),
        "response": str(result.response or ""),
        "response_mode": result.response_mode,
        "safety": result.safety,
        "turn_trace": result.turn_trace,
        "background_context": result.background_context,
        "monologues": result.monologues,
        "effects": [
            {
                "kind": effect.kind,
                "phase": effect.phase,
                "depends_on": list(effect.depends_on),
                "idempotency_key": effect.idempotency_key,
            }
            for effect in result.effects
        ],
    }


async def _run_case(
    case: dict[str, Any],
    agent: AgentSession,
    failure_agent: AgentSession,
    timeout_seconds: float,
    judge_groundedness: bool,
    agent_call_records: list[dict[str, Any]],
    failure_call_records: list[dict[str, Any]],
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        selected_agent = (
            failure_agent
            if case.get("expected_outcome") == "controlled_fallback"
            else agent
        )
        selected_records = (
            failure_call_records
            if case.get("expected_outcome") == "controlled_fallback"
            else agent_call_records
        )
        selected_records.clear()
        USAGE_METER.reset()
        result = await asyncio.wait_for(
            selected_agent.observe(
                str(case["input"]),
                chat_history=[],
                user_memory_context={},
                last_turn_intents=[],
                source={
                    "platform": "eval",
                    "case_id": case["case_id"],
                    "timezone": os.getenv("EVAL_TIMEZONE", "Asia/Shanghai"),
                    "current_date": datetime.now(
                        ZoneInfo(os.getenv("EVAL_TIMEZONE", "Asia/Shanghai"))
                    )
                    .date()
                    .isoformat(),
                },
            ),
            timeout=timeout_seconds,
        )
        agent_usage = USAGE_METER.snapshot()
        groundedness = None
        judge_usage = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": None,
            "models": {},
        }
        if (
            judge_groundedness
            and case.get("expected_outcome") == "grounded_answer"
        ):
            USAGE_METER.reset()
            groundedness = await _judge_groundedness(result)
            judge_usage = USAGE_METER.snapshot()
        argument_semantics = _argument_semantic_assessment(case, selected_records)
        return _assess(
            case,
            result,
            time.monotonic() - started,
            groundedness=groundedness,
            agent_usage=agent_usage,
            judge_usage=judge_usage,
            argument_semantics=argument_semantics,
        )
    except Exception as exc:
        return {
            "case_id": case["case_id"],
            "expected_route": case["expected_route"],
            "actual_route": "error",
            "actual_tools": [],
            "evidence_count": 0,
            "route_ok": False,
            "tools_ok": False,
            "evidence_ok": False,
            "response_ok": False,
            "grounded_sections_ok": False,
            "outcome_ok": False,
            "argument_validation": [],
            "argument_schema_ok": False,
            "argument_policy_ok": False,
            "argument_semantic_ok": False,
            "argument_semantics": {
                "passed": False,
                "checks": [],
                "raw_arguments_persisted": False,
            },
            "budget_ok": False,
            "trace_complete": False,
            "groundedness": None,
            "usage": {"agent": USAGE_METER.snapshot(), "judge": {}},
            "failure_stage": "infrastructure",
            "passed": False,
            "latency_seconds": round(time.monotonic() - started, 2),
            "fallback_reason": f"{type(exc).__name__}: {exc}",
            "input": case["input"],
            "expected_outcome": case.get("expected_outcome"),
            "response": "",
            "response_mode": "",
            "safety": {},
            "turn_trace": {},
            "background_context": {},
            "monologues": [],
            "effects": [],
        }


def _nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * percentile) - 1))
    return round(float(ordered[index]), 4)


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)
    latencies = [float(result.get("latency_seconds") or 0) for result in results]
    grounded = [
        result for result in results if result.get("expected_outcome") == "grounded_answer"
    ]
    fallback = [
        result
        for result in results
        if result.get("expected_outcome") == "controlled_fallback"
    ]

    def passed(field: str, population: list[dict[str, Any]] = results) -> int:
        return sum(result.get(field) is True for result in population)

    agent_tokens = sum(
        int(result.get("usage", {}).get("agent", {}).get("total_tokens") or 0)
        for result in results
    )
    judge_tokens = sum(
        int(result.get("usage", {}).get("judge", {}).get("total_tokens") or 0)
        for result in results
    )
    costs = [
        phase.get("cost_usd")
        for result in results
        for phase in result.get("usage", {}).values()
        if isinstance(phase, dict) and phase.get("cost_usd") is not None
    ]
    failure_stages: dict[str, int] = defaultdict(int)
    for result in results:
        if result.get("failure_stage"):
            failure_stages[str(result["failure_stage"])] += 1
    return {
        "cases": count,
        "passed_cases": passed("passed"),
        "task_success_rate": round(passed("passed") / count, 4) if count else None,
        "route_accuracy": round(passed("route_ok") / count, 4) if count else None,
        "required_tool_recall_rate": (
            round(passed("required_tools_ok") / count, 4) if count else None
        ),
        "allowed_tool_precision_gate_rate": (
            round(passed("allowed_tools_ok") / count, 4) if count else None
        ),
        "forbidden_tool_violation_count": sum(
            result.get("forbidden_tools_ok") is False for result in results
        ),
        "argument_schema_valid_rate": (
            round(passed("argument_schema_ok") / count, 4) if count else None
        ),
        "argument_policy_valid_rate": (
            round(passed("argument_policy_ok") / count, 4) if count else None
        ),
        "argument_semantic_valid_rate": (
            round(passed("argument_semantic_ok") / count, 4) if count else None
        ),
        "evidence_requirement_pass_rate": (
            round(passed("evidence_ok") / count, 4) if count else None
        ),
        "groundedness_pass_rate": (
            round(
                sum(
                    (result.get("groundedness") or {}).get("passed") is True
                    for result in grounded
                )
                / len(grounded),
                4,
            )
            if grounded
            else None
        ),
        "fallback_success_rate": (
            round(passed("outcome_ok", fallback) / len(fallback), 4)
            if fallback
            else None
        ),
        "budget_violation_count": sum(
            result.get("budget_ok") is False for result in results
        ),
        "missing_trace_count": sum(
            result.get("trace_complete") is False for result in results
        ),
        "latency_seconds": {
            "total": round(sum(latencies), 4),
            "p50": _nearest_rank(latencies, 0.5),
            "p95": _nearest_rank(latencies, 0.95),
            "max": round(max(latencies), 4) if latencies else None,
        },
        "usage": {
            "agent_tokens": agent_tokens,
            "judge_tokens": judge_tokens,
            "total_tokens": agent_tokens + judge_tokens,
            "provider_reported_cost_usd": round(sum(float(cost) for cost in costs), 8)
            if costs
            else None,
            "cost_per_turn_usd": round(sum(float(cost) for cost in costs) / count, 8)
            if costs and count
            else None,
        },
        "failure_stages": dict(sorted(failure_stages.items())),
    }


def _write_report(
    path: Path,
    results: list[dict[str, Any]],
    *,
    suite: str,
    judge_groundedness: bool,
) -> None:
    passed = sum(result["passed"] for result in results)
    payload = {
        "run": {
            "provider": os.getenv("LLM_PROVIDER", ""),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_cases": len(results),
            "passed_cases": passed,
            "suite": suite,
            "groundedness_judge_enabled": judge_groundedness,
        },
        "summary": _build_summary(results),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "evals" / "latest_openrouter_live.json",
        help="JSON report path; updated after every case so partial runs survive",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="Run only this case_id; repeat to select multiple cases",
    )
    parser.add_argument(
        "--suite",
        choices=("regression", "holdout", "all"),
        default="regression",
        help="Select the versioned regression set, independent holdout, or both",
    )
    parser.add_argument(
        "--no-groundedness-judge",
        action="store_true",
        help="Skip the OpenRouter claim-evidence judge (enabled by default)",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print progress and summary only; the JSON report still keeps full results",
    )
    args = parser.parse_args()

    _install_usage_meter()

    database.init_db()
    psyche = UserPsyche(
        user_id="live-eval-ephemeral",
        base_attributes=BaseAttributes(),
        thoughts=[],
    )
    agent_call_records: list[dict[str, Any]] = []
    agent_registry = ToolRegistry()
    agent_registry.register(RecordingTool(WebSearchTool(), agent_call_records))
    agent_registry.register(
        RecordingTool(RetrieveMemoryTool(user_id=psyche.user_id), agent_call_records)
    )
    agent = AgentSession(
        persona_id=psyche.user_id,
        user_psyche=psyche,
        memory_store=None,
        thought_cabinet=ThoughtCabinet(interval=999),
        tool_registry=agent_registry,
    )
    failure_call_records: list[dict[str, Any]] = []
    failure_registry = ToolRegistry()
    failure_registry.register(FailingSearchTool(failure_call_records))
    failure_registry.register(
        RecordingTool(
            RetrieveMemoryTool(user_id=psyche.user_id), failure_call_records
        )
    )
    failure_agent = AgentSession(
        persona_id=psyche.user_id,
        user_psyche=psyche,
        memory_store=None,
        thought_cabinet=ThoughtCabinet(interval=999),
        tool_registry=failure_registry,
    )
    regression_cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.suite == "regression":
        cases = regression_cases
    else:
        if not HOLDOUT_CASES_PATH.exists():
            print(
                "holdout_cases.json is not distributed (contains third-party game "
                "dialogue). Run --suite regression, or copy the file locally.",
                file=sys.stderr,
            )
            return 2
        holdout_cases = json.loads(HOLDOUT_CASES_PATH.read_text(encoding="utf-8"))
        cases = holdout_cases if args.suite == "holdout" else [*regression_cases, *holdout_cases]
    if args.case_ids:
        selected = set(args.case_ids)
        cases = [case for case in cases if case["case_id"] in selected]
        missing = selected - {case["case_id"] for case in cases}
        if missing:
            print(f"Unknown case ids: {sorted(missing)}", file=sys.stderr)
            return 2
    results: list[dict[str, Any]] = []

    judge_groundedness = not args.no_groundedness_judge
    provider = os.getenv("LLM_PROVIDER", "byom")
    print(
        f"Live eval provider={provider} suite={args.suite} cases={len(cases)} "
        f"groundedness_judge={judge_groundedness}",
        flush=True,
    )
    for index, case in enumerate(cases, start=1):
        result = await _run_case(
            case,
            agent,
            failure_agent,
            args.timeout,
            judge_groundedness,
            agent_call_records,
            failure_call_records,
        )
        results.append(result)
        _write_report(
            args.output,
            results,
            suite=args.suite,
            judge_groundedness=judge_groundedness,
        )
        mark = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{index:02d}/{len(cases):02d}] {mark} {result['case_id']} "
            f"route={result['actual_route']} tools={result['actual_tools']} "
            f"evidence={result['evidence_count']} latency={result['latency_seconds']}s",
            flush=True,
        )
        if result.get("fallback_reason"):
            print(f"  fallback={result['fallback_reason']}", flush=True)
        if result.get("groundedness"):
            print(
                f"  groundedness={result['groundedness'].get('score')} "
                f"passed={result['groundedness'].get('passed')}",
                flush=True,
            )

    passed = sum(result["passed"] for result in results)
    summary = _build_summary(results)
    print("\nSUMMARY")
    print(f"passed={passed}/{len(results)}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report={args.output.resolve()}")
    if not args.summary_only:
        print("\nRESULTS_JSON")
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
