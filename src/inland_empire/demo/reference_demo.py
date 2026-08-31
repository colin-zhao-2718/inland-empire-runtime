"""Deterministic, provider-free reference experience (docs §3, §7.6).

Runs a scripted three-day tour on the seeded demo persona: day 1 a journal
entry resonates with the ~80% researched thought (+1 progress), day 2 the
same thought internalizes (pending cross-day event), day 3 the event is
surfaced and acknowledged. No real LLM calls happen: the LLM graph nodes are
stubbed with deterministic outputs, and the memory pipeline is skipped.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from inland_empire.demo.demo_persona import (
    DEMO_PERSONA_NAME,
    DemoPersonaOwnershipError,
    ensure_demo_persona,
    reset_demo_state,
)
from inland_empire.logic.response_mode import _analyze_response_mode_heuristic
from inland_empire.persistence import runtime_store as database

DEMO_TURNS = [
    {
        "content": "昨晚我又梦见那座灯塔，夜航的船被海雾吞进去，我站在码头上数船。",
        "voices": [
            {
                "skill_name": "Inland Empire",
                "attribute": "Psyche",
                "dice_roll": "[Psyche 13] -> SUCCESS",
                "passed": True,
                "content": "雾不是天气，是某个没说完的故事一直不肯散场；灯塔每次出现都在等你数到同一艘船。",
                "voice_line": "雾不是天气，是某个没说完的故事一直不肯散场。",
                "intent": "预感",
                "role": "chorus",
                "confidence": 0.92,
            },
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "dice_roll": "[Intellect 6] -> FAIL",
                "passed": False,
                "content": "同一座灯塔在七次梦里出现，位置却各不相同——这不符合任何一张海图。",
                "voice_line": "同一座灯塔在七次梦里出现，位置却各不相同。",
                "intent": "排查矛盾",
                "role": "chorus",
                "confidence": 0.6,
            },
        ],
        "synthesis": "你数到第七艘船的时候，雾把答案又盖回去了。",
    },
    {
        "content": "雾散开之后，灯塔下面的码头尽头站着一个人，一直在等我。",
        "voices": [
            {
                "skill_name": "Inland Empire",
                "attribute": "Psyche",
                "dice_roll": "[Psyche 13] -> SUCCESS",
                "passed": True,
                "content": "灯塔不是用来靠岸的，是用来提醒你：有人一直在等你返航。",
                "voice_line": "灯塔不是用来靠岸的，是用来提醒你有人一直在等你返航。",
                "intent": "预感",
                "role": "chorus",
                "confidence": 0.95,
            },
            {
                "skill_name": "Volition",
                "attribute": "Psyche",
                "dice_roll": "[Psyche 9] -> SUCCESS",
                "passed": True,
                "content": "这一次别数船了，走过去。",
                "voice_line": "这一次别数船了，走过去。",
                "intent": "决断",
                "role": "chorus",
                "confidence": 0.88,
            },
        ],
        "synthesis": "海雾散开的那一刻，灯塔的重量终于落进你身体里。",
    },
    {
        "content": "今天风很轻，猫在脚边打呼噜，什么都没发生。",
        "voices": [
            {
                "skill_name": "Shivers",
                "attribute": "Physique",
                "dice_roll": "[Physique 7] -> SUCCESS",
                "passed": True,
                "content": "风把昨晚的雾吹得很远，港口的方向忽然安静得像有人终于放下了什么。",
                "voice_line": "风把昨晚的雾吹得很远，港口的方向安静得像有人终于放下了什么。",
                "intent": "体感",
                "role": "chorus",
                "confidence": 0.85,
            },
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "dice_roll": "[Intellect 6] -> FAIL",
                "passed": False,
                "content": "没有任何事情发生，这本身就值得怀疑——平静是一种需要解释的状态。",
                "voice_line": "没有任何事情发生，这本身就值得怀疑。",
                "intent": "质疑",
                "role": "chorus",
                "confidence": 0.55,
            },
        ],
        "synthesis": "猫打了个呼噜，替你把那个念头收好了。",
    },
]

_TURNS_BY_MESSAGE = {turn["content"]: turn for turn in DEMO_TURNS}


def run_reference_demo() -> int:
    """Run the offline reference experience against the local demo persona."""
    return asyncio.run(_run())

async def _run() -> int:
    try:
        user_id = ensure_demo_persona()
        # Each run starts from the canonical demo state so the tour is
        # deterministic even after previous runs internalized the lighthouse
        # thought. Only demo-owned personas are ever reset.
        reset_demo_state(user_id)
    except DemoPersonaOwnershipError as exc:
        print("ie demo aborted safely:")
        print(f"  {exc}")
        return 1

    stub_store = MagicMock()
    stub_store.query_user_thought_triggers.return_value = None
    stub_store.sync_user_thought_triggers.return_value = None
    stub_store.count.return_value = 12

    async def _noop_routing(state, *, user_psyche=None):
        return {"anchor_skills": [], "chorus_skills": [], "active_skills": []}

    async def _demo_execute(state, *, user_psyche=None):
        turn = _TURNS_BY_MESSAGE.get(state["message"], {})
        voices = turn.get("voices", [])
        return {"internal_monologues": list(voices), "skill_outputs": list(voices)}

    async def _demo_synthesis(state, *, user_psyche=None):
        turn = _TURNS_BY_MESSAGE.get(state["message"], {})
        base = turn.get("synthesis", "（你的大脑中一片寂静。）")
        events = state.get("pending_internalization_events") or []
        if events:
            names = "、".join(
                str(event.get("thought_name") or "某个念头") for event in events
            )
            base = "那个念头终于落定了——" + names + "。" + base
        return {"response": base}

    with patch(
        "inland_empire.managers.agent_manager.create_memory_store",
        return_value=stub_store,
    ), patch(
        "inland_empire.runtime.agent_runtime.analyze_response_mode",
        side_effect=_analyze_response_mode_heuristic,
    ), patch(
        "inland_empire.core.graph.intent_resonance_node",
        AsyncMock(return_value={}),
    ), patch(
        "inland_empire.core.graph.route_skills_node",
        AsyncMock(side_effect=_noop_routing),
    ), patch(
        "inland_empire.core.graph.execute_skills_node",
        AsyncMock(side_effect=_demo_execute),
    ), patch(
        "inland_empire.core.graph.synthesis_node",
        AsyncMock(side_effect=_demo_synthesis),
    ), patch(
        "inland_empire.cognitive.pipelines.plain.intent_resonance_node",
        AsyncMock(return_value={}),
    ), patch(
        "inland_empire.cognitive.pipelines.plain.route_skills_node",
        AsyncMock(side_effect=_noop_routing),
    ), patch(
        "inland_empire.cognitive.pipelines.plain.execute_skills_node",
        AsyncMock(side_effect=_demo_execute),
    ), patch(
        "inland_empire.cognitive.pipelines.plain.synthesis_node",
        AsyncMock(side_effect=_demo_synthesis),
    ), patch(
        "inland_empire.logic.fact_memory.run_post_persist_memory_pipeline"
    ):
        from inland_empire.managers.agent_manager import AgentManager
        from inland_empire.runtime.agent_runtime import AgentRuntime

        manager = AgentManager()
        runtime = AgentRuntime(agent_manager=manager)

        print("Inland Empire — 参考体验（离线，无真实 LLM 调用）")
        print("Persona: demo（一座海边小城，住了一年的夜班接线员）")
        print()

        for index, turn in enumerate(DEMO_TURNS, start=1):
            result = await runtime.observe(
                DEMO_PERSONA_NAME,
                turn["content"],
                save_policy="save",
                source={"platform": "demo"},
            )
            print(f"━━━ 第 {index} 天 ━━━")
            print(f"你写：{turn['content']}")
            print()
            for monologue in result.monologues:
                mark = "✓" if monologue.get("passed") else "✗"
                skill = monologue.get("skill_name", "?")
                attr = monologue.get("attribute", "?")
                dice = monologue.get("dice_roll", "")
                content = monologue.get("content", "")
                print(f"  [{skill} ({attr}) {dice}] {mark}")
                print(f"    {content}")
                print()
            if result.response:
                print("━━━ Synthesis ━━━")
                print(result.response)
                print()
            if result.thought_research_resonance_event:
                rre = result.thought_research_resonance_event
                print(
                    "  🔬 共鸣：{}（{}/{}）".format(
                        rre.get("name", "?"),
                        rre.get("progress_before", 0),
                        rre.get("required_progress", 0),
                    )
                )
            for event in result.internalization_events:
                print(f"  🧠 念头落定：{event.get('thought_name', '?')}")
            print()

        _print_final_status(user_id)
    return 0


def _print_final_status(user_id: str) -> None:
    profile = database.get_user_profile(user_id)
    if profile is None:
        return
    attrs = profile.base_attributes
    print("━━━ Persona 状态 ━━━")
    print(
        f"属性：I:{attrs.intellect} P:{attrs.psyche} PH:{attrs.physique} M:{attrs.motorics}"
    )
    print("思维阁：")
    for thought in profile.thoughts:
        state = thought.state.value if hasattr(thought.state, "value") else str(thought.state)
        print(
            f"  [{state.upper()}] {thought.name} ({thought.progress}/{thought.required_progress})"
        )
    stats = database.list_user_skill_stats(user_id)
    print("技能统计：")
    for skill_name in sorted(stats):
        stat = stats[skill_name]
        print(
            f"  {skill_name}: 激活 {int(stat.get('activated_count', 0))} 次 / 共鸣 {int(stat.get('resonated_count', 0))} 次"
        )
