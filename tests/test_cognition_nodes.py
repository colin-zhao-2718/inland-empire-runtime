from unittest.mock import AsyncMock, patch

import pytest

from inland_empire.core.nodes.cognition import (
    AnchorSkillOutput,
    ChorusSkillOutput,
    FreeformSkillOutput,
    _needs_freeform_length_retry,
    _sanitize_skill_result,
    _simulate_grounded_skill,
    _simulate_skill,
    route_skills_node,
)
from inland_empire.core.output_contract import (
    VALID_VOICE_RELATIONS,
    count_units,
)
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.logic.skills_router import route_skills


@pytest.mark.asyncio
async def test_route_skills_node_uses_grounded_mode_for_reality_questions():
    state = {
        "message": "现在适合去伊朗旅游吗？",
        "chat_history": [],
        "safety_triggered": False,
        "resonated_skill": None,
        "forced_volition": False,
        "needs_background": True,
        "background_types": ["travel", "risk"],
        "recommended_anchor_skills": ["Encyclopedia"],
        "suggested_chorus_skills": ["Half Light", "Inland Empire", "Endurance"],
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.route_skills", new_callable=AsyncMock
    ) as mock_route:
        result = await route_skills_node(state, user_psyche=psyche)

    assert result["anchor_skills"] == ["Encyclopedia"]
    # New output protocol: one primary voice + at most two auxiliary voices.
    assert result["chorus_skills"] == ["Half Light", "Inland Empire"]
    assert result["active_skills"] == [
        "Encyclopedia",
        "Half Light",
        "Inland Empire",
    ]
    mock_route.assert_not_called()


@pytest.mark.asyncio
async def test_route_skills_node_filters_distress_chorus_skills():
    state = {
        "message": "我最近真的很痛苦。",
        "chat_history": [],
        "safety_triggered": False,
        "safety_severity": "distress",
        "safety_style_mode": "softened",
        "safety_allow_skill_chorus": True,
        "resonated_skill": None,
        "forced_volition": False,
        "needs_background": False,
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.route_skills", new_callable=AsyncMock
    ) as mock_route:
        mock_route.return_value = ["Half Light", "Drama", "Inland Empire"]
        result = await route_skills_node(state, user_psyche=psyche)

    # Distress filter removes Half Light and Drama, keeps Inland Empire
    assert result["anchor_skills"] == []
    assert result["chorus_skills"] == ["Inland Empire"]
    assert result["active_skills"] == ["Inland Empire"]


@pytest.mark.asyncio
async def test_route_skills_node_restricts_high_risk_to_safe_skills():
    state = {
        "message": "我不想活了。",
        "chat_history": [],
        "safety_triggered": False,
        "safety_severity": "high_risk",
        "safety_style_mode": "restricted",
        "safety_allow_skill_chorus": False,
        "resonated_skill": None,
        "forced_volition": False,
        "needs_background": False,
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.route_skills", new_callable=AsyncMock
    ) as mock_route:
        mock_route.return_value = ["Half Light", "Authority", "Volition"]
        result = await route_skills_node(state, user_psyche=psyche)

    # High-risk filter keeps only safe skills; Volition survives both anchor and chorus filters
    assert result["anchor_skills"] == ["Volition"]
    assert result["chorus_skills"] == ["Volition"]
    assert "Volition" in result["active_skills"]


@pytest.mark.asyncio
async def test_route_skills_node_passes_memory_context_to_freeform_router():
    state = {
        "message": "How should I bring this up with them?",
        "chat_history": [{"role": "user", "content": "I need to say something hard."}],
        "safety_triggered": False,
        "resonated_skill": None,
        "forced_volition": False,
        "needs_background": False,
        "user_memory_context": {
            "profile_slots": [{"slot_key": "home_city", "value": "Hangzhou"}],
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.route_skills", new_callable=AsyncMock
    ) as mock_route:
        mock_route.return_value = ["Empathy"]

        result = await route_skills_node(state, user_psyche=psyche)

    assert result["chorus_skills"] == ["Empathy"]
    mock_route.assert_awaited_once_with(
        psyche,
        "How should I bring this up with them?",
        chat_history=[{"role": "user", "content": "I need to say something hard."}],
        user_memory_context={
            "profile_slots": [{"slot_key": "home_city", "value": "Hangzhou"}],
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
    )


@pytest.mark.asyncio
async def test_route_skills_node_caps_freeform_mode_to_single_primary_skill():
    state = {
        "message": "我不知道该不该现在和他摊牌。",
        "chat_history": [],
        "safety_triggered": False,
        "resonated_skill": None,
        "forced_volition": False,
        "needs_background": False,
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.route_skills", new_callable=AsyncMock
    ) as mock_route:
        mock_route.return_value = ["Logic", "Inland Empire", "Volition"]

        result = await route_skills_node(state, user_psyche=psyche)

    # Freeform now returns up to 3 voices for polyphonic comments
    assert result["anchor_skills"] == []
    assert result["chorus_skills"] == ["Logic", "Inland Empire", "Volition"]
    assert result["active_skills"] == ["Logic", "Inland Empire", "Volition"]


@pytest.mark.asyncio
async def test_route_skills_renders_compact_memory_block_in_router_prompt():
    psyche = UserPsyche(user_id="test_user")

    with (
        patch.dict("os.environ", {"LLM_DYNAMIC_SKILL_ROUTING": "1"}),
        patch("inland_empire.logic.skills_router.extract_structured") as mock_extract,
    ):
        mock_extract.return_value = []

        await route_skills(
            psyche,
            "How should I bring this up with them?",
            chat_history=[{"role": "user", "content": "I need to say something hard."}],
            user_memory_context={
                "profile_slots": [{"slot_key": "home_city", "value": "Hangzhou"}],
                "memory_entries": [{"summary": "Prefers direct feedback"}],
            },
        )

    prompt = mock_extract.call_args.args[1]
    assert "技能路由器" in prompt
    assert "【长期记忆 (仅供连续性参考)】" in prompt
    assert "- home city: Hangzhou" in prompt
    assert "- Prefers direct feedback" in prompt


def test_sanitize_skill_result_drops_factual_fields_from_grounded_chorus():
    result = _sanitize_skill_result(
        skill_name="Half Light",
        role="chorus",
        grounded_mode=True,
        result={
            "confidence": 0.81,
            "voice_line": "你在摸刀刃。",
            "intent": "把风险变成恐惧",
            "emotional_function": "fear",
            "world_claim": "当前不适合前往。",
            "judgment": "不合适",
            "reasons": ["冲突升级"],
            "uncertainty": "局势波动",
        },
    )

    assert result["voice_line"] == "你在摸刀刃。"
    assert result["emotional_function"] == "fear"
    assert result["world_claim"] == ""
    assert result["judgment"] == ""
    assert result["reasons"] == []
    assert result["uncertainty"] == ""


def test_freeform_length_retry_only_checks_length():
    assert _needs_freeform_length_retry(
        {"voice_line": "风里有青草味，也有未完成的诗。"}
    )
    assert not _needs_freeform_length_retry(
        {
            "voice_line": (
                "风里有青草味，也有未完成的诗。旧地狱的灯从毕业帽边缘擦过去，"
                "但这不是诅咒，只是下一次检定开始前，那种过分郑重的安静。"
                "你已经被允许毕业，可骰子还在桌面上轻轻转。"
            )
        }
    )


@pytest.mark.asyncio
async def test_simulate_skill_includes_compact_memory_context_without_overriding_facts():
    state = {
        "message": "Should I confront them directly?",
        "chat_history": [
            {"role": "user", "content": "Should I confront them directly?"}
        ],
        "agent_mode": "conversation",
        "response_mode": "grounded",
        "direct_answer_required": True,
        "disable_lore_context": True,
        "needs_background": True,
        "background_context": {
            "summary": "The colleague has already missed two deadlines.",
            "risk_level": "medium",
            "factual_claims": ["They missed two deadlines this month."],
            "uncertainties": ["We do not know why yet."],
        },
        "anchor_skills": ["Empathy"],
        "chorus_skills": [],
        "user_memory_context": {
            "profile_slots": [{"slot_key": "communication_style", "value": "Direct"}],
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.cognition.agenerate_structured",
        new_callable=AsyncMock,
    ) as mock_generate:
        mock_generate.return_value = {
            "confidence": 0.88,
            "world_claim": "They missed two deadlines this month.",
            "judgment": "Direct but calm feedback makes sense.",
            "reasons": ["The pattern is already visible."],
            "uncertainty": "We still need their side of the story.",
            "voice_line": "Say it plainly, not cruelly.",
            "intent": "Keep the advice grounded.",
        }

        await _simulate_skill("Empathy", state, psyche)

    system_prompt = mock_generate.await_args.args[0]
    context = mock_generate.await_args.args[3]
    assert mock_generate.await_args.kwargs["use_fast_first"] is True
    assert "Prefers direct feedback" in system_prompt
    assert "Do not let memory overwrite reality" in system_prompt
    assert "They missed two deadlines this month." in system_prompt
    assert "Prefers direct feedback" in context["memory_context"]


@pytest.mark.asyncio
async def test_grounded_anchor_retries_when_judgment_is_missing():
    state = {
        "message": "现在去伊朗旅游合适吗？",
        "chat_history": [{"role": "user", "content": "现在去伊朗旅游合适吗？"}],
        "background_context": {
            "summary": "当前不建议前往伊朗。区域冲突风险高。",
            "risk_level": "high",
            "factual_claims": ["多国官方建议不要前往"],
            "uncertainties": ["局势快速变化"],
        },
        "direct_answer_required": True,
        "env_context": {},
    }

    with patch(
        "inland_empire.core.nodes.cognition.agenerate_structured",
        new_callable=AsyncMock,
    ) as mock_generate:
        mock_generate.side_effect = [
            {
                "confidence": 0.7,
                "world_claim": "当前不建议前往伊朗。",
                "judgment": "",
                "reasons": ["旅行风险高"],
                "uncertainty": "局势快速变化",
                "voice_line": "旧辞典翻到最硬的一页。",
                "intent": "钉死现实背景",
            },
            {
                "confidence": 0.88,
                "world_claim": "当前不建议前往伊朗。",
                "judgment": "不建议前往",
                "reasons": ["旅行风险高"],
                "uncertainty": "局势快速变化",
                "voice_line": "旧辞典翻到最硬的一页。",
                "intent": "钉死现实背景",
            },
        ]

        result = await _simulate_grounded_skill(
            skill_name="Encyclopedia",
            role="anchor",
            state=state,
            context={},
            roll=type("Roll", (), {"success": True})(),
        )

    assert result["judgment"] == "不建议前往"
    assert mock_generate.await_count == 2
    assert all(
        call.kwargs["use_fast_first"] is True for call in mock_generate.await_args_list
    )


@pytest.mark.asyncio
async def test_simulate_skill_freeform_continues_when_lore_lookup_fails():
    state = {
        "message": "Should I tell them directly?",
        "chat_history": [{"role": "user", "content": "Should I tell them directly?"}],
        "agent_mode": "conversation",
        "response_mode": "dramatic",
        "needs_background": False,
        "user_memory_context": {
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
    }
    psyche = UserPsyche(user_id="test_user")

    with (
        patch("inland_empire.core.nodes.cognition.LoreStore") as mock_lore_store,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_structured",
            new_callable=AsyncMock,
        ) as mock_generate,
    ):
        mock_lore_store.return_value.query.side_effect = RuntimeError("embedding down")
        mock_generate.return_value = {
            "confidence": 0.82,
            "world_claim": "",
            "judgment": "Say it plainly.",
            "reasons": ["Clarity will help."],
            "uncertainty": "",
            "voice_line": "Say it plainly.",
            "intent": "Keep it direct.",
        }

        result = await _simulate_skill("Empathy", state, psyche)

    assert result["content"] == "Say it plainly."
    assert mock_generate.await_args.kwargs["use_fast_first"] is True
    assert mock_generate.await_args.args[3]["disable_lore_context"] is True


@pytest.mark.asyncio
async def test_logic_freeform_skips_tool_call_for_non_math_questions():
    state = {
        "message": "你知道宇宙冷漠吗，我们的人生究竟有什么意义呢",
        "chat_history": [
            {"role": "user", "content": "你知道宇宙冷漠吗，我们的人生究竟有什么意义呢"}
        ],
        "agent_mode": "conversation",
        "response_mode": "dramatic",
        "needs_background": False,
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")

    with (
        patch("inland_empire.core.nodes.cognition.LoreStore") as mock_lore_store,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_with_tools",
            new_callable=AsyncMock,
        ) as mock_tools,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_structured",
            new_callable=AsyncMock,
        ) as mock_generate,
    ):
        mock_lore_store.return_value.query.return_value = []
        mock_generate.return_value = {
            "confidence": 0.8,
            "world_claim": "",
            "judgment": "先从你自己的选择开始。",
            "reasons": [],
            "uncertainty": "",
            "voice_line": "先从你自己的选择开始。",
            "intent": "Keep it grounded.",
        }

        result = await _simulate_skill("Logic", state, psyche)

    assert result["content"] == "先从你自己的选择开始。"
    mock_tools.assert_not_awaited()
    mock_generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_freeform_skill_uses_bounded_fallback_when_model_result_is_empty():
    state = {
        "message": "你知道你的语气很drama吗，华丽又空洞，张扬又虚伪",
        "chat_history": [],
        "agent_mode": "conversation",
        "response_mode": "dramatic",
        "needs_background": False,
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")

    with (
        patch("inland_empire.core.nodes.cognition.LoreStore") as mock_lore_store,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_structured",
            new_callable=AsyncMock,
        ) as mock_generate,
    ):
        mock_lore_store.return_value.query.return_value = []
        mock_generate.return_value = {}

        result = await _simulate_skill("Empathy", state, psyche)

    assert "网络声部暂时失真" in result["content"]
    assert "不应把臆测伪装成结论" in result["content"]
    assert mock_generate.await_count == 1
    assert mock_generate.await_args_list[0].kwargs["use_fast_first"] is True


# ---------------------------------------------------------------------------
# Output protocol: schema fields, relation/priority, voice budget
# ---------------------------------------------------------------------------


def test_skill_output_schemas_declare_relation_and_priority():
    for schema in (AnchorSkillOutput, ChorusSkillOutput, FreeformSkillOutput):
        fields = schema.model_fields
        assert "relation" in fields
        assert "priority" in fields
        assert fields["relation"].default == "supports"
    assert AnchorSkillOutput.model_fields["priority"].default == 1
    assert ChorusSkillOutput.model_fields["priority"].default == 2


@pytest.mark.asyncio
async def test_simulate_skill_assigns_relation_and_priority_from_roster():
    state = {
        "message": "灯塔又亮了。",
        "chat_history": [],
        "agent_mode": "conversation",
        "response_mode": "dramatic",
        "needs_background": False,
        "anchor_skills": [],
        "chorus_skills": ["Logic", "Inland Empire", "Half Light"],
        "active_skills": ["Logic", "Inland Empire", "Half Light"],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")
    payloads = {
        "Logic": {
            "confidence": 0.9,
            "world_claim": "",
            "judgment": "先把最确定的一点说出来。",
            "reasons": [],
            "uncertainty": "",
            "voice_line": "先把最确定的一点说出来，别让雾替你做决定。",
            "intent": "保持秩序",
        },
        "Inland Empire": {
            "confidence": 0.8,
            "world_claim": "",
            "judgment": "",
            "reasons": [],
            "uncertainty": "",
            "voice_line": "灯塔的光在雾里变成一只没有合上的眼睛。",
            "intent": "制造画面",
        },
        "Half Light": {
            "confidence": 0.7,
            "world_claim": "",
            "judgment": "",
            "reasons": [],
            "uncertainty": "",
            "voice_line": "光后面可能有东西，别背对着它。",
            "intent": "制造警觉",
        },
    }

    with (
        patch("inland_empire.core.nodes.cognition.LoreStore") as mock_lore_store,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_structured",
            new_callable=AsyncMock,
        ) as mock_generate,
    ):
        mock_lore_store.return_value.query.return_value = []
        mock_generate.side_effect = [
            payloads["Logic"],
            payloads["Inland Empire"],
            payloads["Half Light"],
        ]

        logic = await _simulate_skill("Logic", state, psyche)
        inland = await _simulate_skill("Inland Empire", state, psyche)
        half_light = await _simulate_skill("Half Light", state, psyche)

    assert logic["relation"] == "supports"
    assert logic["priority"] == 1
    assert inland["relation"] == "echoes"
    assert inland["priority"] == 2
    assert half_light["relation"] == "contrasts"
    assert half_light["priority"] == 3
    assert {
        logic["relation"],
        inland["relation"],
        half_light["relation"],
    } <= VALID_VOICE_RELATIONS
    for voice in (logic, inland, half_light):
        assert voice["dice_roll"]
        assert voice["skill_name"]
        assert "passed" in voice
        assert voice["intent"]


@pytest.mark.asyncio
async def test_simulate_skill_fits_overlong_voice_line_at_backend_boundary():
    state = {
        "message": "灯塔又亮了。",
        "chat_history": [],
        "agent_mode": "conversation",
        "response_mode": "dramatic",
        "needs_background": False,
        "anchor_skills": [],
        "chorus_skills": ["Logic"],
        "active_skills": ["Logic"],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")
    overlong_voice = "句。" * 200

    with (
        patch("inland_empire.core.nodes.cognition.LoreStore") as mock_lore_store,
        patch(
            "inland_empire.core.nodes.cognition.agenerate_structured",
            new_callable=AsyncMock,
        ) as mock_generate,
    ):
        mock_lore_store.return_value.query.return_value = []
        mock_generate.return_value = {
            "confidence": 0.8,
            "world_claim": "",
            "judgment": "",
            "reasons": [],
            "uncertainty": "",
            "voice_line": overlong_voice,
            "intent": "保持秩序",
        }

        result = await _simulate_skill("Logic", state, psyche)

    assert count_units(result["voice_line"]) <= 120
    assert result["voice_line"]
    assert result["relation"] == "supports"
    assert result["priority"] == 1
