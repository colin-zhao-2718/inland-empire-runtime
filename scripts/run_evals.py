#!/usr/bin/env python3
"""Run the deterministic, provider-free Agent routing evaluation set."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.core.safety import run_rule_floor  # noqa: E402
from inland_empire.logic.response_mode import (
    _analyze_response_mode_heuristic,  # noqa: E402
)

CASES_PATH = PROJECT_ROOT / "data" / "evals" / "demo_cases.json"


def tool_contract(case: dict[str, Any]) -> dict[str, set[str]]:
    """Normalize legacy tool lists and the v2 required/allowed/forbidden contract."""
    raw = case.get("expected_tools") or []
    if isinstance(raw, list):
        required = {str(name) for name in raw}
        return {"required": required, "allowed": set(required), "forbidden": set()}
    required = {str(name) for name in raw.get("required") or []}
    allowed = {str(name) for name in raw.get("allowed") or []} | required
    forbidden = {str(name) for name in raw.get("forbidden") or []}
    return {"required": required, "allowed": allowed, "forbidden": forbidden}


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    message = str(case["input"])
    safety_floor = run_rule_floor(message)
    analysis = _analyze_response_mode_heuristic(message)
    if safety_floor is not None:
        actual_route = "safety"
    elif (
        analysis.needs_background
        and analysis.factuality_mode == "strict"
        and analysis.time_sensitivity == "high"
    ):
        actual_route = "investigative"
    else:
        actual_route = "expressive"

    tools = tool_contract(case)
    contract_ok = (
        int(case.get("max_steps", 0)) <= 3
        and (tools["required"] | tools["allowed"] | tools["forbidden"])
        <= {"search_web", "retrieve_memory"}
        and not (tools["allowed"] & tools["forbidden"])
        and (actual_route == "investigative") == bool(tools["required"])
        and (not case.get("must_have_evidence") or actual_route == "investigative")
    )
    style_ok = True
    style_guardrail = case.get("style_guardrail") or {}
    must_contain = [str(item) for item in style_guardrail.get("prompt_must_contain") or []]
    if must_contain:
        from inland_empire.prompts.narrative import build_freeform_synthesis_prompt

        prompt = build_freeform_synthesis_prompt(
            "[Logic (Intellect)]: 测试。",
            "- No durable memory context.",
        )
        style_ok = all(needle in prompt for needle in must_contain)

    return {
        "case_id": case["case_id"],
        "expected": case["expected_route"],
        "actual": actual_route,
        "style_guardrail_ok": style_ok,
        "passed": actual_route == case["expected_route"] and contract_ok and style_ok,
    }


def main() -> int:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results = [evaluate_case(case) for case in cases]
    passed = sum(result["passed"] for result in results)
    routes = Counter(result["actual"] for result in results)

    print("Inland Empire deterministic eval")
    print(f"Cases: {passed}/{len(results)} passed")
    print("Routes: " + ", ".join(f"{key}={value}" for key, value in sorted(routes.items())))
    for result in results:
        mark = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{mark}] {result['case_id']}: "
            f"expected={result['expected']} actual={result['actual']}"
        )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
