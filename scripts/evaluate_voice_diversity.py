"""Real-LLM voice diversity evaluation over a fixed input set.

Runs the full cognitive pipeline on each case and records the per-turn
metrics the backend now collects: skill pairwise cosine similarity,
synthesis/voice overlap, lore relevance, voice lengths, LLM call count,
retry count, fallback count, and turn latency. Writes a JSON report.

Usage (real LLM, optional lore RAG):

    ENABLE_DYNAMIC_LORE_RAG=1 .venv/bin/python scripts/evaluate_voice_diversity.py \
        --limit 6 --out data/eval_voice_diversity.json

This is a dev/eval tool: it makes real provider calls and is not part of
``scripts/verify_all.sh``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inland_empire.managers.agent_manager import AgentManager

EVAL_SET: list[dict[str, Any]] = [
    {"message": "你好", "tags": ["short", "greeting"]},
    {"message": "今天好累，什么都不想干。", "tags": ["short", "mood"]},
    {"message": "我最近真的很痛苦，不知道该怎么办。", "tags": ["mood", "distress"]},
    {"message": "现在适合去伊朗旅游吗？", "tags": ["question", "reality"]},
    {"message": "帮我比较一下在杭州和成都工作生活的利弊。", "tags": ["question", "complex"]},
    {"message": "如果路灯会说话，它会对我说什么？", "tags": ["absurd", "poetic"]},
    {"message": "你知道宇宙冷漠吗，我们的人生究竟有什么意义呢", "tags": ["philosophy"]},
    {"message": "今天地铁上有人踩了我一脚，一句话都没说。", "tags": ["story", "social"]},
]


def _aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = [
        "llm_call_count",
        "retry_count",
        "fallback_count",
        "sibling_retry_count",
        "synthesis_repair_count",
        "lore_query_count",
        "skill_pair_max_cosine",
        "synthesis_voice_overlap",
        "lore_max_relevance",
        "turn_latency_ms",
    ]
    totals: dict[str, float] = {key: 0.0 for key in numeric_keys}
    for report in reports:
        metrics = report.get("metrics") or {}
        for key in numeric_keys:
            totals[key] += float(metrics.get(key, 0.0))
    count = max(len(reports), 1)
    return {
        "cases": len(reports),
        "averages": {key: round(total / count, 3) for key, total in totals.items()},
        "voice_lengths": [
            length
            for report in reports
            for length in (report.get("metrics") or {}).get("voice_lengths", [])
        ],
    }


async def evaluate_one(session: Any, case: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        result = await session.observe(
            case["message"],
            chat_history=[{"role": "user", "content": case["message"]}],
        )
        metrics = dict(result.turn_trace.get("metrics") or {})
        report: dict[str, Any] = {
            "message": case["message"],
            "tags": case["tags"],
            "response": result.response[:120],
            "skills": [str(s) for s in result.active_skills],
            "monologue_count": len(result.monologues),
            "metrics": metrics,
        }
    except Exception as exc:  # noqa: BLE001 - eval must survive a bad case
        report = {
            "message": case["message"],
            "tags": case["tags"],
            "error": f"{type(exc).__name__}: {exc}",
            "metrics": {},
        }
    report["wall_time_ms"] = round((time.monotonic() - started) * 1000, 1)
    return report


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=len(EVAL_SET),
        help="Only evaluate the first N cases (default: all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/eval_voice_diversity.json"),
        help="JSON report output path.",
    )
    parser.add_argument(
        "--persona",
        default="cli-default",
        help="Persona id for the ephemeral eval session.",
    )
    args = parser.parse_args()

    cases = EVAL_SET[: args.limit]
    manager = AgentManager()
    session = manager.build_ephemeral_session(args.persona)

    print(
        f"[eval] running {len(cases)} cases with the real LLM pipeline "
        f"(persona={args.persona})...",
        flush=True,
    )
    reports: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[eval] {index}/{len(cases)} {case['message']!r}", flush=True)
        reports.append(await evaluate_one(session, case))

    report = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cases": reports,
        "aggregate": _aggregate(reports),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[eval] report written to {args.out}", flush=True)
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
