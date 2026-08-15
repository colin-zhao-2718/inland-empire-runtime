import asyncio

import pytest

from inland_empire.core.nodes.evidence import (
    SOLVER_SYSTEM_PROMPT,
    _has_unsupported_negative_claim,
    evaluate_evidence_node,
    investigation_fallback_node,
    solve_with_evidence_node,
)
from inland_empire.core.nodes.execution import execute_plan_node
from inland_empire.core.nodes.narrative import synthesis_node
from inland_empire.core.nodes.planning import (
    plan_investigation_node,
    validate_plan_node,
)
from inland_empire.core.psyche_model import BaseAttributes, UserPsyche
from inland_empire.tools.base import Evidence, ExecutionBudget, ToolResult
from inland_empire.tools.memory import RetrieveMemoryTool
from inland_empire.tools.registry import ToolRegistry
from inland_empire.tools.web_search import WebSearchTool


class _Tool:
    input_schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }

    def __init__(self, name: str, *, delay: float = 0.0):
        self.name = name
        self.description = name
        self.delay = delay
        self.calls: list[dict] = []

    async def __call__(self, arguments: dict) -> ToolResult:
        self.calls.append(arguments)
        if self.delay:
            await asyncio.sleep(self.delay)
        return ToolResult(
            step_id=self.name,
            ok=True,
            summary=arguments["value"],
            evidence=[Evidence(source_type="test", title=self.name, claim="ok")],
        )


def test_solver_prompt_forbids_absence_of_evidence_claims():
    assert "Absence of a relevant search result is not evidence" in SOLVER_SYSTEM_PROMPT
    assert "retrieval timestamp" in SOLVER_SYSTEM_PROMPT
    assert 'Never claim "no warning"' in SOLVER_SYSTEM_PROMPT
    assert "Source titles and URLs are provenance metadata" in SOLVER_SYSTEM_PROMPT


def test_negative_claim_gate_requires_explicit_no_warning_evidence():
    response = (
        "**Facts (可验证事实)**\n证据中未提及任何暴雨预警。\n\n"
        "**Inference (推断)**\n风险较低。\n\n"
        "**Expression (表达)**\n目前没有暴雨预警。"
    )
    weather_only = [
        Evidence(source_type="weather", title="Forecast", claim="多云转晴，38℃")
    ]
    explicit_clear = [
        Evidence(source_type="weather", title="Warnings", claim="当前无预警")
    ]

    assert _has_unsupported_negative_claim(response, weather_only) is True
    assert _has_unsupported_negative_claim(response, explicit_clear) is False


@pytest.mark.asyncio
async def test_web_search_tool_excludes_title_only_results(monkeypatch):
    async def fake_search(*_args, **_kwargs):
        return {
            "results": [
                {
                    "title": "Title only",
                    "url": "https://example.test/empty",
                    "snippet": "",
                },
                {
                    "title": "Supported result",
                    "url": "https://example.test/supported",
                    "snippet": "The official notice says the service is available.",
                },
            ]
        }

    monkeypatch.setattr(
        "inland_empire.tools.web_search.asearch_web_queries", fake_search
    )
    result = await WebSearchTool()({"queries": ["current service status"]})

    assert result.ok is True
    assert len(result.evidence) == 1
    assert result.evidence[0].title == "Supported result"
    assert "1 usable results from 2 candidates" in result.summary


def _plan(*steps: dict) -> dict:
    return {
        "goal": "test",
        "steps": list(steps),
        "answer_requirements": [],
        "stop_condition": "done",
    }


def _step(step_id: str, tool: str = "search_web", **extra) -> dict:
    return {
        "id": step_id,
        "tool": tool,
        "arguments": {"value": step_id},
        "depends_on": [],
        "purpose": "test",
        **extra,
    }


@pytest.mark.asyncio
async def test_investigative_response_survives_final_synthesis():
    psyche = UserPsyche(user_id="u1", base_attributes=BaseAttributes(), thoughts=[])
    result = await synthesis_node(
        {
            "investigation_response": "evidence-backed answer",
            "response": "evidence-backed answer",
            "skill_outputs": [],
            "internal_monologues": [],
        },
        user_psyche=psyche,
    )
    assert result["response"] == "evidence-backed answer"


@pytest.mark.asyncio
async def test_executor_runs_all_three_independent_steps_with_parallel_limit_two():
    registry = ToolRegistry()
    tool = _Tool("search_web")
    registry.register(tool)
    state = {
        "plan_valid": True,
        "investigation_plan": _plan(_step("s1"), _step("s2"), _step("s3")),
    }

    result = await execute_plan_node(
        state,
        tool_registry=registry,
        budget=ExecutionBudget(max_steps=3, max_parallel_tools=2),
    )

    assert {item.step_id for item in result["tool_results"]} == {"s1", "s2", "s3"}
    assert len(tool.calls) == 3


@pytest.mark.asyncio
async def test_executor_enforces_deadline_during_tool_await():
    registry = ToolRegistry()
    registry.register(_Tool("search_web", delay=0.2))

    result = await execute_plan_node(
        {
            "plan_valid": True,
            "investigation_plan": _plan(_step("slow")),
        },
        tool_registry=registry,
        budget=ExecutionBudget(deadline_seconds=0.01),
    )

    assert result["tool_results"][0].ok is False
    assert result["tool_results"][0].error_code == "TIMEOUT"


def test_empty_evidence_falls_back_after_replan_budget_is_exhausted():
    result = evaluate_evidence_node(
        {
            "all_evidence": [],
            "tool_results": [ToolResult("s1", False, "failed")],
            "replans_used": 1,
            "max_replans": 1,
        }
    )
    assert result["needs_replan"] is False
    assert result["evidence_sufficient"] is False
    assert result["replan_reason"] == "No usable evidence after replan budget exhausted"


def test_investigation_fallback_is_explicit_and_has_no_sources():
    result = investigation_fallback_node(
        {"replan_reason": "No usable evidence after replan budget exhausted"}
    )

    assert "不能可靠回答" in result["response"]
    assert result["background_context"]["sources"] == []
    assert result["turn_trace"]["fallback_reason"]
    assert "investigation_failed_without_registry_bypass" in result["turn_trace"][
        "degradations"
    ]


@pytest.mark.asyncio
async def test_grounded_solver_preserves_evidence_excerpt_for_eval(monkeypatch):
    captured_prompt = ""

    async def fake_generate(*_args, **_kwargs):
        nonlocal captured_prompt
        captured_prompt = str(_args[0])
        return (
            "**Facts (可验证事实)**\n- A fact\n\n"
            "**Inference (推断)**\n- An inference\n\n"
            "**Expression (表达)**\nA summary"
        )

    monkeypatch.setattr(
        "inland_empire.core.nodes.evidence.agenerate_response", fake_generate
    )
    result = await solve_with_evidence_node(
        {
            "message": "What changed?",
            "evidence_summary": "Evidence collected",
            "all_evidence": [
                Evidence(
                    source_type="tier1_official",
                    title="Official notice",
                    url="https://example.test/notice",
                    claim="The policy changed on 2026-07-01.",
                    retrieved_at="2026-07-31T00:00:00+00:00",
                )
            ],
            "user_memory_context": {},
            "env_context": {"current_date": "2026-07-31"},
        }
    )

    assert result["background_context"]["sources"] == [
        {
            "source_id": "E1",
            "source_type": "tier1_official",
            "title": "Official notice",
            "url": "https://example.test/notice",
            "excerpt": "The policy changed on 2026-07-01.",
            "retrieved_at": "2026-07-31T00:00:00+00:00",
        }
    ]
    assert "Current user-local date: 2026-07-31" in captured_prompt


def test_plan_validation_rejects_arguments_that_do_not_match_tool_schema():
    registry = ToolRegistry()
    registry.register(_Tool("search_web"))
    plan = _plan(_step("s1"))
    plan["steps"][0]["arguments"] = {"unexpected": 42}

    result = validate_plan_node(
        {"investigation_plan": plan},
        tool_registry=registry,
    )
    assert result["plan_valid"] is False
    assert "arguments" in result["plan_validation_error"]
    assert result["turn_trace"]["argument_validation"] == [
        {
            "step_id": "s1",
            "tool": "search_web",
            "schema_valid": False,
            "policy_valid": True,
            "error_codes": ["schema_validation_failed"],
        }
    ]


def test_plan_validation_records_payload_free_argument_success():
    registry = ToolRegistry()
    registry.register(_Tool("search_web"))

    result = validate_plan_node(
        {"investigation_plan": _plan(_step("s1"))},
        tool_registry=registry,
    )

    assert result["plan_valid"] is True
    assert result["turn_trace"]["argument_validation"] == [
        {
            "step_id": "s1",
            "tool": "search_web",
            "schema_valid": True,
            "policy_valid": True,
            "error_codes": [],
        }
    ]
    assert "arguments" not in result["turn_trace"]["argument_validation"][0]


def test_memory_tool_binds_user_id_outside_planner_arguments(monkeypatch):
    captured: list[str] = []

    def fake_context(user_id, **_kwargs):
        captured.append(user_id)
        return {"profile_slots": [], "memory_entries": []}

    monkeypatch.setattr(
        "inland_empire.tools.memory.build_user_memory_context", fake_context
    )
    tool = RetrieveMemoryTool(user_id="authenticated-user")

    asyncio.run(tool({}))

    assert captured == ["authenticated-user"]
    assert "user_id" not in tool.input_schema.get("properties", {})


@pytest.mark.asyncio
async def test_planner_timeout_returns_a_fallback_state(monkeypatch):
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "1")
    async def never_returns(*_args, **_kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(
        "inland_empire.core.nodes.planning.planner_timeout_seconds", lambda: 0.01
    )
    monkeypatch.setattr(
        "inland_empire.core.nodes.planning.agenerate_structured", never_returns
    )

    result = await plan_investigation_node(
        {
            "message": "latest news",
            "user_memory_context": {},
        },
        tool_registry=ToolRegistry(),
    )

    assert result["investigation_plan"] is None
    assert result["plan_error"] == "planner_timeout"
    assert result["turn_trace"]["fallback_reason"] == "plan_generation_timeout"


@pytest.mark.asyncio
async def test_planner_disables_lore_retrieval(monkeypatch):
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "1")
    captured_context = None

    async def fake_generate(*_args, **kwargs):
        nonlocal captured_context
        captured_context = kwargs["context"]
        return _plan(_step("s1"))

    monkeypatch.setattr(
        "inland_empire.core.nodes.planning.agenerate_structured", fake_generate
    )
    await plan_investigation_node(
        {"message": "latest news", "user_memory_context": {}},
        tool_registry=ToolRegistry(),
    )

    assert captured_context["disable_lore_context"] is True


@pytest.mark.asyncio
async def test_planner_prompt_includes_current_date(monkeypatch):
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "1")
    captured_prompt = ""

    async def fake_generate(prompt, *_args, **_kwargs):
        nonlocal captured_prompt
        captured_prompt = prompt
        return _plan(_step("s1"))

    monkeypatch.setattr(
        "inland_empire.core.nodes.planning.agenerate_structured", fake_generate
    )
    await plan_investigation_node(
        {
            "message": "latest news",
            "user_memory_context": {},
            "env_context": {"current_date": "2026-07-31"},
        },
        tool_registry=ToolRegistry(),
    )

    assert "2026-07-31" in captured_prompt


@pytest.mark.asyncio
async def test_deterministic_planner_adds_absolute_date_to_search_query(monkeypatch):
    monkeypatch.setenv("LLM_DYNAMIC_PLANNING", "0")

    result = await plan_investigation_node(
        {
            "message": "今天上海天气如何？",
            "user_memory_context": {},
            "env_context": {"current_date": "2026-07-31"},
        },
        tool_registry=ToolRegistry(),
    )

    query = result["investigation_plan"]["steps"][0]["arguments"]["queries"][0]
    assert "今天上海天气如何？" in query
    assert "current date: 2026-07-31" in query
