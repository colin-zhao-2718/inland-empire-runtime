from unittest.mock import AsyncMock, patch

import pytest

from inland_empire.core.nodes.narrative import (
    compose_plan_node,
    synthesis_node,
    thought_cabinet_node,
)
from inland_empire.core.nodes.thought_activation import thought_activation_node
from inland_empire.core.output_contract import (
    SynthesisBudget,
    count_paragraphs,
    count_units,
    response_repeats_voice_line,
    synthesis_needs_repair,
)
from inland_empire.core.psyche_model import Thought, ThoughtState, UserPsyche
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.persistence import runtime_store as database
from inland_empire.prompts.narrative import (
    build_freeform_compression_prompt,
    build_freeform_synthesis_prompt,
    build_grounded_synthesis_prompt,
)
from tests.path_helpers import build_runtime_test_paths


@pytest.fixture
def isolated_sqlite_db(tmp_path, monkeypatch):
    db_path = build_runtime_test_paths(tmp_path, db_name="test_runtime.db").runtime_db
    monkeypatch.setattr(
        "inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path)
    )
    database.init_db()
    return database


def _seed_runtime_thought(
    db,
    *,
    user_id: str,
    thought_definition_id: str,
    name: str,
    state: str = "internalized",
    source_type: str = "user_generated",
    semantic_text_version: str = "v_test",
):
    db.upsert_thought_definition(
        thought_definition_id=thought_definition_id,
        source_type=source_type,
        creator_user_id=user_id if source_type == "user_generated" else None,
        name=name,
        problem=f"{name} çš„é—®é¢˜",
        resolution=f"{name} çš„ç»“è®º",
        research_modifiers={"logic": -1},
        resolution_modifiers={"empathy": 1},
        event_buffs={"on_rain": {"shivers": 1}},
        narrative_override=f"{name} çš„æ—ç™½åç½®",
        required_progress=4,
        trigger_semantics=["é›¨", "æ€€ç–‘", name],
        semantic_text_version=semantic_text_version,
        image_prompt=f"{name} image",
        image_url=f"/images/{thought_definition_id}.png",
    )
    return db.create_user_thought(
        user_id=user_id,
        thought_definition_id=thought_definition_id,
        state=state,
        progress=2,
    )


def test_thought_cabinet_node_does_not_mutate_progress():
    psyche = UserPsyche(
        user_id="test_user",
        thoughts=[
            Thought(
                id="thought_1",
                name="æ²¥é’å“²å­¦",
                state=ThoughtState.RESEARCHING,
                progress=1,
                required_progress=2,
            )
        ],
    )

    result = thought_cabinet_node(
        {}, user_psyche=psyche, thought_cabinet=ThoughtCabinet()
    )

    # Single-writer rule (docs/product_direction.md §7.1b): the cabinet never
    # mutates the in-memory psyche; progress/state are owned exclusively by
    # the atomic advance_thought_research effect.
    assert psyche.thoughts[0].state == ThoughtState.RESEARCHING
    assert psyche.thoughts[0].progress == 1
    assert result == {}


@pytest.mark.asyncio
async def test_synthesis_node_uses_answer_first_prompt_for_grounded_mode():
    state = {
        "message": "çŽ°åœ¨é€‚åˆåŽ»ä¼Šæœ—æ—…æ¸¸å—ï¼Ÿ",
        "skill_outputs": [
            {
                "skill_name": "Encyclopedia",
                "attribute": "Intellect",
                "content": "ä¸æŽ¨èå‰å¾€ã€‚",
                "role": "anchor",
                "judgment": "ä¸æŽ¨èå‰å¾€",
                "world_claim": "å½“å‰ä¸å»ºè®®å‰å¾€ä¼Šæœ—æ—…æ¸¸ã€‚",
                "reasons": ["æ—…è¡Œé£Žé™©é«˜", "å±€åŠ¿ä¸ç¨³å®š"],
                "uncertainty": "å±€åŠ¿å¿«é€Ÿå˜åŒ–ã€‚",
                "voice_line": "æ—§è¾žå…¸ä¸ä¼šæ›¿ä½ æŒ¡ä¸‹è¾¹å¢ƒçº¿ã€‚",
                "confidence": 0.92,
                "intent": "é’‰æ­»çŽ°å®žèƒŒæ™¯",
            },
            {
                "skill_name": "Half Light",
                "attribute": "Intellect",
                "content": "ä½ æ­£åœ¨é è¿‘åˆ€åˆƒã€‚",
                "role": "chorus",
                "judgment": "",
                "world_claim": "",
                "reasons": [],
                "uncertainty": "",
                "voice_line": "ä½ æ­£åœ¨é è¿‘åˆ€åˆƒã€‚",
                "confidence": 0.8,
                "intent": "æŠŠé£Žé™©å˜æˆèº«ä½“ææƒ§",
            },
        ],
        "background_context": {
            "summary": "å½“å‰ä¸å»ºè®®å‰å¾€ä¼Šæœ—ã€‚é£Žé™©é«˜ã€‚",
            "risk_level": "high",
            "factual_claims": ["å¤šå›½å®˜æ–¹å»ºè®®ä¸è¦å‰å¾€"],
            "uncertainties": ["å±€åŠ¿å˜åŒ–å¿«"],
            "sources": [
                {"title": "Travel Advisory", "url": "https://travel.state.gov"}
            ],
        },
        "compose_plan": {
            "must_include_judgment": True,
            "must_include_reasons": True,
            "dominant_voice": "Encyclopedia",
            "secondary_voices": ["Half Light"],
            "answer_style": "factual_spine_plus_dramatic_chorus",
        },
        "needs_background": True,
        "chat_history": [],
        "user_memory_context": {
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response", new_callable=AsyncMock
    ) as mock_generate:
        grounded_clean = (
            "不太适合。眼下的现实比风景更硬，已知风险和局势不稳定都要求你先把安全放在前面。"
            * 4
            + "\n\n"
            + "疑神疑鬼可以提醒你注意代价，但不能替你决定；可坚韧不拔仍在问你，是否愿意把事实看清之后再行动。"
            * 4
        )
        mock_generate.side_effect = [
            "**核心事实与风险**\n1. 不太适合。",
            grounded_clean,
        ]

        result = await synthesis_node(state, user_psyche=psyche)

    assert "不太适合" in result["response"]
    prompt = mock_generate.await_args_list[0].args[0]
    rewrite_prompt = mock_generate.await_args_list[1].args[0]
    assert "Narrator / Composer" in prompt
    assert "anchor" in prompt
    assert "factual spine + dramatic chorus" in prompt
    assert "Markdown" in prompt
    assert "Prefers direct feedback" in prompt
    assert "长期记忆" in prompt
    assert "把下面这段回答重写成更像破碎侦探内心剧场的连续 prose。" in rewrite_prompt
    assert "【长期记忆 (仅供连续性参考)】" in rewrite_prompt
    assert "Prefers direct feedback" in rewrite_prompt
    assert "Do not let memory overwrite reality" in rewrite_prompt
    assert mock_generate.await_count == 2
    assert all(
        call.kwargs["use_fast_first"] is True for call in mock_generate.await_args_list
    )


@pytest.mark.asyncio
async def test_synthesis_node_returns_safety_override_for_short_circuit():
    psyche = UserPsyche(user_id="test_user")
    state = {
        "message": "æˆ‘ä»Šæ™šæƒ³è‡ªæ€ã€‚",
        "safety_short_circuit": True,
        "safety_override": "è¯·ç«‹åˆ»è”ç³»çŽ°å®žä¸­çš„äººå¹¶å¯»æ±‚ç´§æ€¥æ”¯æŒã€‚",
    }

    result = await synthesis_node(state, user_psyche=psyche)

    assert result["response"] == "è¯·ç«‹åˆ»è”ç³»çŽ°å®žä¸­çš„äººå¹¶å¯»æ±‚ç´§æ€¥æ”¯æŒã€‚"


@pytest.mark.asyncio
async def test_synthesis_node_appends_safety_constraints_for_freeform_mode():
    psyche = UserPsyche(user_id="test_user")
    state = {
        "message": "æˆ‘æœ€è¿‘çœŸçš„å¾ˆç—›è‹¦ã€‚",
        "skill_outputs": [
            {
                "skill_name": "Volition",
                "attribute": "Psyche",
                "content": "å…ˆç«™ç¨³ã€‚",
                "role": "chorus",
            }
        ],
        "chat_history": [],
        "user_memory_context": {
            "memory_entries": [{"summary": "Prefers direct feedback"}],
        },
        "safety_style_mode": "softened",
        "safety_min_response_requirements": ["acknowledge_pain", "be_direct"],
        "safety_needs_support_resources": False,
    }

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response", new_callable=AsyncMock
    ) as mock_generate:
        mock_generate.return_value = "æˆ‘çŸ¥é“ä½ å¾ˆç—›è‹¦ã€‚å…ˆåˆ«ä¸€ä¸ªäººæ‰›ç€ã€‚"
        await synthesis_node(state, user_psyche=psyche)

    prompt = mock_generate.await_args.args[0]
    assert mock_generate.await_args.kwargs["use_fast_first"] is True
    assert "Safety constraints:" in prompt
    assert "Soften the voice" in prompt
    assert "acknowledge_pain, be_direct" in prompt
    assert "Prefers direct feedback" in prompt
    assert "长期记忆" in prompt


def test_freeform_synthesis_prompt_is_direct_and_demo_friendly():
    prompt = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
    )

    assert "内心独白" in prompt
    assert "控制在 2-3 段" in prompt
    assert "不用动作括号" in prompt or "不要用动作括号" in prompt


def test_thought_activation_node_skips_thought_trigger_in_strict_factual_mode():
    psyche = UserPsyche(user_id="test_user")

    class StubMemoryStore:
        def query_user_thought_triggers(self, *_args, **_kwargs):
            raise AssertionError("thought triggers should be disabled")

    result = thought_activation_node(
        {
            "message": "çŽ°åœ¨åŽ»ä¼Šæœ—æ—…æ¸¸åˆé€‚å—ï¼Ÿ",
            "user_id": "test_user",
            "needs_background": True,
            "factuality_mode": "strict",
        },
        user_psyche=psyche,
        memory_store=StubMemoryStore(),
    )

    assert result == {}


def test_thought_activation_node_short_circuits_without_candidates():
    psyche = UserPsyche(user_id="test_user")

    class StubMemoryStore:
        def query_user_thought_triggers(self, *_args, **_kwargs):
            raise AssertionError("candidate query should be skipped")

    with (
        patch(
            "inland_empire.core.nodes.thought_activation.database.list_eligible_user_thought_ids",
            return_value=[],
        ),
        patch(
            "inland_empire.core.nodes.thought_activation.log_trace"
        ) as mock_log_trace,
    ):
        result = thought_activation_node(
            {
                "message": "æˆ‘ä¸çŸ¥é“è‡ªå·±ä¸ºä»€ä¹ˆè¿™ä¹ˆç–²æƒ«",
                "user_id": "test_user",
            },
            user_psyche=psyche,
            memory_store=StubMemoryStore(),
        )

    assert result["turn_trace"]["thought_activation"]["eligible_user_thought_ids"] == []
    assert "internal_monologues" not in result
    assert "thought_activation_event" not in result
    short_circuit_events = [
        call.args[1] for call in mock_log_trace.call_args_list if len(call.args) >= 2
    ]
    assert "thought_activation_short_circuit" in short_circuit_events


def test_thought_activation_node_does_not_pollute_from_game_seeded_without_owned_activatable_thoughts(
    isolated_sqlite_db,
):
    user_id = isolated_sqlite_db.create_user("game_seeded_reference_only", "hash")
    _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_reference_only",
        name="åªä½œå‚è€ƒçš„æ€ç»´",
        state="researching",
        source_type="game_seeded",
    )

    class StubMemoryStore:
        def query_user_thought_triggers(self, *_args, **_kwargs):
            raise AssertionError("candidate query should be skipped")

    result = thought_activation_node(
        {
            "message": "è¿™å¥è¯å¾ˆåƒåŽŸä½œé‡Œçš„æŸä¸ªæ€ç»´",
            "user_id": user_id,
        },
        user_psyche=UserPsyche(user_id=user_id, thoughts=[]),
        memory_store=StubMemoryStore(),
    )

    assert result["turn_trace"]["thought_activation"]["eligible_user_thought_ids"] == []
    assert "internal_monologues" not in result
    assert "thought_activation_event" not in result


def test_list_eligible_user_thought_ids_only_returns_internalized(isolated_sqlite_db):
    user_id = isolated_sqlite_db.create_user("eligibility_user", "hash")
    _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_internalized",
        name="å·²ç»å†…åŒ–çš„æ€€ç–‘",
        state="internalized",
    )
    _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_discovered",
        name="å°šæœªç ”ç©¶çš„æ€€ç–‘",
        state="discovered",
    )
    _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_researching",
        name="ç ”ç©¶ä¸­çš„æ€€ç–‘",
        state="researching",
    )
    _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_forgotten",
        name="è¢«é—å¿˜çš„æ€€ç–‘",
        state="forgotten",
    )

    eligible_ids = isolated_sqlite_db.list_eligible_user_thought_ids(user_id)

    assert len(eligible_ids) == 1
    payload = isolated_sqlite_db.get_runtime_thought_payload(eligible_ids[0], user_id)
    assert payload is not None
    assert payload["state"] == "internalized"
    assert payload["is_activatable"] is True


def test_thought_activation_node_uses_sqlite_truth_and_hydrates_runtime_payload(
    isolated_sqlite_db,
):
    user_id = isolated_sqlite_db.create_user("owner_user", "hash")
    user_thought_id = _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_sqlite_truth",
        name="SQLite é‡Œçš„çœŸç›¸",
        state="internalized",
        semantic_text_version="v_debug",
    )
    psyche = UserPsyche(user_id=user_id, thoughts=[])

    class StubMemoryStore:
        def query_user_thought_triggers(
            self, _message, _user_id, candidate_ids, n_results=1
        ):
            assert candidate_ids == [user_thought_id]
            return {
                "id": user_thought_id,
                "document": "é”™è¯¯çš„ Chroma æ–‡æœ¬",
                "metadata": {
                    "name": "é”™è¯¯çš„ Chroma åç§°",
                    "source_type": "user_generated",
                    "state": "forgotten",
                    "is_activatable": "false",
                },
                "score": 0.93,
            }

    result = thought_activation_node(
        {
            "message": "æˆ‘åœ¨é›¨é‡Œåˆå¼€å§‹æ€€ç–‘è‡ªå·±",
            "user_id": user_id,
            "turn_id": "turn-sqlite-truth",
        },
        user_psyche=psyche,
        memory_store=StubMemoryStore(),
    )

    assert result["internal_monologues"][0]["skill_name"] == "Subconscious"
    assert result["thought_activation_event"] == {
        "user_thought_id": user_thought_id,
        "thought_definition_id": "def_sqlite_truth",
        "name": "SQLite é‡Œçš„çœŸç›¸",
        "state": "internalized",
        "source_type": "user_generated",
        "semantic_text_version": "v_debug",
        "score": 0.93,
        "inventory_present": False,
        "surfaced_as_whisper": True,
    }
    assert psyche.thoughts == []

    assert "effect_intents" in result
    effects = result["effect_intents"]
    assert len(effects) == 1
    assert effects[0].kind == "record_thought_activation"
    assert effects[0].payload["user_thought_id"] == user_thought_id
    assert effects[0].phase == "post_turn"


def test_thought_activation_node_emits_event_without_duplication_when_inventory_already_hydrated(
    isolated_sqlite_db,
):
    user_id = isolated_sqlite_db.create_user("hydrated_inventory_user", "hash")
    user_thought_id = _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=user_id,
        thought_definition_id="def_hydrated_inventory",
        name="Already present doubt",
        state="internalized",
    )
    psyche = UserPsyche(
        user_id=user_id,
        thoughts=[
            Thought(
                id=user_thought_id,
                user_thought_id=user_thought_id,
                thought_definition_id="def_hydrated_inventory",
                name="Already present doubt",
                state=ThoughtState.INTERNALIZED,
                progress=2,
                required_progress=4,
            )
        ],
    )

    class StubMemoryStore:
        def query_user_thought_triggers(
            self, _message, _user_id, candidate_ids, n_results=1
        ):
            assert candidate_ids == [user_thought_id]
            return {
                "id": user_thought_id,
                "document": "runtime",
                "metadata": {"source_type": "user_generated"},
                "score": 0.89,
            }

    result = thought_activation_node(
        {
            "message": "the rain brought that doubt back again",
            "user_id": user_id,
            "turn_id": "turn-hydrated-inventory",
        },
        user_psyche=psyche,
        memory_store=StubMemoryStore(),
    )

    assert result["thought_activation_event"] == {
        "user_thought_id": user_thought_id,
        "thought_definition_id": "def_hydrated_inventory",
        "name": "Already present doubt",
        "state": "internalized",
        "source_type": "user_generated",
        "semantic_text_version": "v_test",
        "score": 0.89,
        "inventory_present": True,
        "surfaced_as_whisper": True,
    }
    assert len(result["internal_monologues"]) == 1
    assert len(psyche.thoughts) == 1


def test_thought_activation_node_does_not_activate_other_users_thought(
    isolated_sqlite_db,
):
    owner_id = isolated_sqlite_db.create_user("owner_only", "hash")
    other_user_id = isolated_sqlite_db.create_user("other_only", "hash")
    owner_thought_id = _seed_runtime_thought(
        isolated_sqlite_db,
        user_id=owner_id,
        thought_definition_id="def_owner_only",
        name="åªå±žäºŽ A çš„æ€ç»´",
        state="internalized",
    )

    class StubMemoryStore:
        def __init__(self):
            self.user_calls = 0

        def query_user_thought_triggers(self, *_args, **_kwargs):
            self.user_calls += 1
            return {
                "id": owner_thought_id,
                "document": "owner",
                "metadata": {"source_type": "user_generated"},
                "score": 0.95,
            }

    memory_store = StubMemoryStore()
    result = thought_activation_node(
        {
            "message": "è¿™å¥è¯çœ‹èµ·æ¥ä¹Ÿåƒé‚£ä¸ªæ€ç»´",
            "user_id": other_user_id,
        },
        user_psyche=UserPsyche(user_id=other_user_id, thoughts=[]),
        memory_store=memory_store,
    )

    assert result["turn_trace"]["thought_activation"]["eligible_user_thought_ids"] == []
    assert "internal_monologues" not in result
    assert "thought_activation_event" not in result
    assert memory_store.user_calls == 0


def test_compose_plan_prefers_anchor_then_chorus():
    state = {
        "skill_outputs": [
            {"skill_name": "Encyclopedia", "role": "anchor"},
            {"skill_name": "Half Light", "role": "chorus"},
            {"skill_name": "Inland Empire", "role": "chorus"},
        ],
        "direct_answer_required": True,
        "needs_background": True,
    }

    result = compose_plan_node(state)

    assert result["compose_plan"]["dominant_voice"] == "Encyclopedia"
    assert result["compose_plan"]["secondary_voices"] == [
        "Half Light",
        "Inland Empire",
    ]


def test_freeform_synthesis_prompt_includes_internalization_block():
    plain = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
    )
    assert "最近沉淀的思维" not in plain

    with_event = build_freeform_synthesis_prompt(
        "[Inland Empire (Psyche)]: 那个念头还在门后。",
        "- Prefers direct feedback",
        internalization_block="- 灯塔守望：刚刚从研究沉淀为内化。",
    )
    assert "最近沉淀的思维" in with_event
    assert "灯塔守望" in with_event
    assert "禁止转成对用户的心理分析" in with_event


def test_freeform_synthesis_prompt_carries_style_guardrail():
    prompt = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
    )
    assert "尖锐但绝不羞辱" in prompt
    assert "禁止羞辱用户人格" in prompt
    assert "盲从者" in prompt  # explicitly banned example
    assert "10. 用户提出了明确问题" not in prompt  # only when direct answer required

    with_question = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
        direct_answer_required=True,
    )
    assert "10. 用户提出了明确问题" in with_question
    assert "尖锐但绝不羞辱" in with_question


# ---------------------------------------------------------------------------
# Output protocol: prompt, budget repair, and bounded fallback
# ---------------------------------------------------------------------------


def test_freeform_prompt_declares_narrator_owned_main_narrative():
    prompt = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。\n[Inland Empire (Psyche)]: 梦在门后。",
        "- Prefers direct feedback",
    )

    assert "综合回应负责“主叙事”" in prompt
    assert "默认 2 段" in prompt
    assert "250–350 字" in prompt
    assert "120–180 词" in prompt
    assert "禁止逐段改写或完整复述技能声音" in prompt
    assert "只保留一个结尾式追问" in prompt
    assert "同一意象" in prompt


def test_grounded_prompt_uses_two_paragraph_output_budget():
    prompt = build_grounded_synthesis_prompt(
        background_summary="当前不建议前往。",
        risk_level="high",
        factual_claims="- 多国官方建议不要前往",
        uncertainties="- 局势快速变化",
        compose_plan={"dominant_voice": "Encyclopedia"},
        anchor_block="[Encyclopedia] judgment=不建议前往",
        chorus_block="[Half Light] voice_line=刀在雾里",
        memory_context_block="- Prefers direct feedback",
    )

    assert "默认 2 段" in prompt
    assert "250–350 字" in prompt
    assert "120–180 词" in prompt
    assert "只允许在结尾保留一个玩家式问题" in prompt
    assert "禁止逐段改写或完整复述技能声音" in prompt


def test_freeform_compression_prompt_is_one_shot_and_voice_aware():
    prompt = build_freeform_compression_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
        draft="",
    )

    assert "只执行一次压缩重写" in prompt
    assert "默认 2 段" in prompt
    assert "禁止逐段改写或完整复述技能声音" in prompt
    assert "只保留一个结尾式追问" in prompt


def test_freeform_prompt_uses_dynamic_budget_when_passed():
    prompt = build_freeform_synthesis_prompt(
        "[Logic (Intellect)]: 先说重点。",
        "- Prefers direct feedback",
        budget=SynthesisBudget(80, 160, 40, 80, 1, 2),
    )
    assert "输出 1–2 段连续 prose" in prompt
    assert "中文控制在 80–160 字" in prompt
    assert "默认 2 段" not in prompt


@pytest.mark.asyncio
async def test_synthesis_node_accepts_compact_single_paragraph_for_short_input():
    state = {
        "message": "你好",
        "skill_outputs": [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "content": "先说重点。",
                "voice_line": "先把最确定的一点说出来，剩下的可以等。",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "intent": "保持秩序",
            }
        ],
        "chat_history": [],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")
    compact = "一句落在紧凑预算内的短回应。" + "词。" * 85

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response",
        new_callable=AsyncMock,
        return_value=compact,
    ) as mock_generate:
        result = await synthesis_node(state, user_psyche=psyche)

    assert mock_generate.await_count == 1
    assert result["response"] == compact


def test_short_synthesis_needs_repair():
    assert synthesis_needs_repair("只说一句。")


def test_two_paragraph_shape_is_measurable():
    assert count_paragraphs("第一段。\n\n第二段。") == 2


def test_near_copied_voice_line_needs_repair():
    assert response_repeats_voice_line(
        "先把那个最确定的一点说出来，再决定下一步。",
        ["先把最确定的一点说出来，再决定下一步。"],
    )


@pytest.mark.asyncio
async def test_synthesis_node_compresses_overlong_freeform_once():
    state = {
        "message": "你好",
        "skill_outputs": [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "content": "先说重点。",
                "voice_line": "先把最确定的一点说出来。",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "intent": "保持秩序",
            }
        ],
        "chat_history": [],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")
    overlong = "一段失控的独白。" * 80
    compressed = (
        "第一段保留主叙事和最有张力的判断，不再把所有声音逐一复述；"
        "剩下的安静里，仍然有一个问题等着被问。\n\n"
        "第二段只让其他声音提供一个侧面观察，选择仍然留给你；"
        "你可以先完成今天能完成的那一小步。"
    )

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response", new_callable=AsyncMock
    ) as mock_generate:
        mock_generate.side_effect = [overlong, compressed]
        result = await synthesis_node(state, user_psyche=psyche)

    assert mock_generate.await_count == 2
    assert result["response"] == compressed
    assert count_units(result["response"]) <= 350
    repair_prompt = mock_generate.await_args_list[1].args[0]
    assert "压缩重写" in repair_prompt


@pytest.mark.asyncio
async def test_synthesis_node_repairs_copied_skill_voice_once():
    state = {
        "message": "你好",
        "skill_outputs": [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "content": "先把最确定的一点说出来。",
                "voice_line": "先把最确定的一点说出来。",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "intent": "保持秩序",
            }
        ],
        "chat_history": [],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")
    copied = "第一段。先把最确定的一点说出来。\n\n第二段。"
    clean = (
        "第一段重新编排过，只保留主叙事里最确定的那一点；其他声音退到幕后，"
        "不再抄写任何一句，只把张力留在判断里。\n\n"
        "第二段留下一个可以由你继续决定的空间；今晚先做最小的一步，"
        "答案可以等，选择始终在你手里。"
    )

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response", new_callable=AsyncMock
    ) as mock_generate:
        mock_generate.side_effect = [copied, clean]
        result = await synthesis_node(state, user_psyche=psyche)

    assert mock_generate.await_count == 2
    assert result["response"] == clean
    assert "先把最确定的一点说出来" not in result["response"]


@pytest.mark.asyncio
async def test_synthesis_node_returns_bounded_fallback_when_llm_raises():
    state = {
        "message": "你好",
        "skill_outputs": [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "content": "先说重点。",
                "voice_line": "先把最确定的一点说出来。",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "intent": "保持秩序",
            }
        ],
        "chat_history": [],
        "user_memory_context": {},
    }
    psyche = UserPsyche(user_id="test_user")

    with patch(
        "inland_empire.core.nodes.narrative.agenerate_response",
        new_callable=AsyncMock,
        side_effect=RuntimeError("provider down"),
    ):
        result = await synthesis_node(state, user_psyche=psyche)

    assert result["response"].strip()
    assert "[ 信号丢失 ]" not in result["response"]
    assert count_units(result["response"]) >= 250
    assert count_units(result["response"]) <= 350
