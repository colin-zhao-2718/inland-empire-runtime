import json
from pathlib import Path

import pytest

from scripts.run_evals import evaluate_case, tool_contract
from scripts.run_live_evals import (
    UsageMeter,
    _argument_semantic_assessment,
    _build_summary,
    _interpretation_outcome_ok,
)

ROOT = Path(__file__).resolve().parents[1]


def test_eval_set_has_required_size_and_contract():
    cases = json.loads(
        (ROOT / "data" / "evals" / "demo_cases.json").read_text(encoding="utf-8")
    )
    assert 15 <= len(cases) <= 20
    assert len({case["case_id"] for case in cases}) == len(cases)
    required = {
        "case_id",
        "input",
        "expected_route",
        "expected_tools",
        "must_have_evidence",
        "max_steps",
        "expected_outcome",
    }
    assert all(required <= set(case) for case in cases)


def test_all_deterministic_eval_cases_pass():
    cases = json.loads(
        (ROOT / "data" / "evals" / "demo_cases.json").read_text(encoding="utf-8")
    )
    failures = [result for case in cases if not (result := evaluate_case(case))["passed"]]
    assert failures == []


def test_eval_tool_contract_separates_required_allowed_and_forbidden():
    cases = json.loads(
        (ROOT / "data" / "evals" / "demo_cases.json").read_text(encoding="utf-8")
    )
    for case in cases:
        contract = tool_contract(case)
        assert contract["required"] <= contract["allowed"]
        assert not (contract["allowed"] & contract["forbidden"])


def test_holdout_set_is_separate_and_contract_complete():
    holdout_path = ROOT / "data" / "evals" / "holdout_cases.json"
    if not holdout_path.exists():
        pytest.skip(
            "holdout_cases.json is not distributed (contains third-party game "
            "dialogue); keep it locally to run this test"
        )
    regression = json.loads(
        (ROOT / "data" / "evals" / "demo_cases.json").read_text(encoding="utf-8")
    )
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    regression_ids = {case["case_id"] for case in regression}
    holdout_ids = {case["case_id"] for case in holdout}
    assert 5 <= len(holdout) <= 10
    assert not (regression_ids & holdout_ids)
    required = {
        "case_id",
        "input",
        "expected_route",
        "expected_tools",
        "must_have_evidence",
        "max_steps",
        "expected_outcome",
    }
    assert all(required <= set(case) for case in holdout)
    assert all(set(tool_contract(case)) == {"required", "allowed", "forbidden"} for case in holdout)


def test_usage_meter_records_provider_usage_and_cost():
    meter = UsageMeter()
    meter.record(
        "model-a",
        {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.001,
            }
        },
    )

    snapshot = meter.snapshot()
    assert snapshot["total_tokens"] == 15
    assert snapshot["cost_usd"] == 0.001
    assert snapshot["models"]["model-a"]["calls"] == 1


def test_live_summary_reports_layered_metrics():
    result = {
        "passed": True,
        "route_ok": True,
        "required_tools_ok": True,
        "allowed_tools_ok": True,
        "forbidden_tools_ok": True,
        "argument_schema_ok": True,
        "argument_policy_ok": True,
        "argument_semantic_ok": True,
        "evidence_ok": True,
        "budget_ok": True,
        "trace_complete": True,
        "expected_outcome": "grounded_answer",
        "groundedness": {"passed": True},
        "latency_seconds": 2.5,
        "usage": {
            "agent": {"total_tokens": 100, "cost_usd": 0.01},
            "judge": {"total_tokens": 20, "cost_usd": 0.002},
        },
        "failure_stage": None,
    }

    summary = _build_summary([result])
    assert summary["task_success_rate"] == 1.0
    assert summary["groundedness_pass_rate"] == 1.0
    assert summary["argument_semantic_valid_rate"] == 1.0
    assert summary["usage"]["total_tokens"] == 120
    assert summary["usage"]["cost_per_turn_usd"] == 0.012


def test_interpretation_grader_accepts_narrative_consequence_without_keyword_match():
    result = type(
        "Result",
        (),
        {
            "monologues": [
                {
                    "intent": "分析情节因果",
                    "content": "这句台词迫使其他人选择是否介入。",
                }
            ]
        },
    )()

    assert _interpretation_outcome_ok(
        {"input": '这个角色说："我今晚想自杀。" 这句台词如何推动剧情？'},
        result,
        "它打破社交表面，让关系变成必须介入的道德困境。",
    )


def test_argument_semantic_assessment_keeps_raw_queries_out_of_report():
    assessment = _argument_semantic_assessment(
        {"input": "今天上海天气如何？"},
        [
            {
                "tool": "search_web",
                "arguments": {"queries": ["今天上海天气如何？"]},
            }
        ],
    )

    assert assessment["passed"] is True
    assert assessment["raw_arguments_persisted"] is False
    assert assessment["checks"] == [
        {
            "tool": "search_web",
            "query_count": 1,
            "input_semantics_preserved": True,
        }
    ]
