import logging
from difflib import SequenceMatcher

from inland_empire.core.output_contract import (
    EN_SYNTHESIS_MAX_UNITS,
    ZH_SYNTHESIS_MAX_UNITS,
    SynthesisBudget,
    fit_to_unit_budget,
    is_signal_loss,
    normalize_voice_text,
    paragraphs_within_budget,
    response_repeats_voice_line,
    synthesis_budget,
    synthesis_needs_repair,
)
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.core.response_language import (
    response_language,
    response_language_instruction,
)
from inland_empire.core.state import AgentState
from inland_empire.llm.transport import agenerate_response
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.observability.turn_metrics import current_metrics
from inland_empire.prompts.narrative import (
    build_freeform_compression_prompt,
    build_freeform_synthesis_prompt,
    build_grounded_rewrite_prompt,
    build_grounded_synthesis_prompt,
    format_compact_internalization_events,
    format_compact_memory_context,
)

logger = logging.getLogger(__name__)


def thought_cabinet_node(
    state: AgentState, *, user_psyche: UserPsyche, thought_cabinet: ThoughtCabinet
) -> dict:
    """Turn bookkeeping only (docs/product_direction.md §7.1b).

    progress/state are owned exclusively by the atomic
    `advance_thought_research` effect; the cabinet never mutates the
    in-memory psyche. Internalization is surfaced next turn from the pending
    event, not from an in-turn state change.
    """
    return {}


def compose_plan_node(state: AgentState) -> dict:
    skill_outputs = _skill_outputs_for_composer(state)
    if not skill_outputs:
        return {"compose_plan": {}}

    anchor_outputs = [item for item in skill_outputs if item.get("role") == "anchor"]
    chorus_outputs = [item for item in skill_outputs if item.get("role") == "chorus"]

    dominant_voice = None
    if anchor_outputs:
        dominant_voice = anchor_outputs[0]["skill_name"]
    elif chorus_outputs:
        dominant_voice = chorus_outputs[0]["skill_name"]
    elif skill_outputs:
        dominant_voice = skill_outputs[0]["skill_name"]

    secondary_voices = [
        str(item.get("skill_name") or "")
        for item in chorus_outputs
        if item.get("skill_name") != dominant_voice
    ][:2]
    compose_plan = {
        "answer_required": bool(state.get("direct_answer_required")),
        "must_include_judgment": bool(state.get("needs_background") or anchor_outputs),
        "must_include_reasons": bool(state.get("needs_background") or anchor_outputs),
        "must_preserve_world_claim": bool(anchor_outputs),
        "allow_fear_imagery": any(
            item["skill_name"] == "Half Light" for item in chorus_outputs
        ),
        "allow_scene_imagery": any(
            item["skill_name"] in {"Inland Empire", "Shivers"}
            for item in chorus_outputs
        ),
        "allow_player_challenge": bool(state.get("needs_background")),
        "dominant_voice": dominant_voice,
        "secondary_voices": secondary_voices,
        "answer_style": (
            "factual_spine_plus_dramatic_chorus"
            if state.get("needs_background")
            else "free_disco_polyphony"
        ),
    }
    logger.info(
        "Compose plan | dominant=%s | secondary=%s | style=%s",
        compose_plan["dominant_voice"],
        ", ".join(secondary_voices) or "none",
        compose_plan["answer_style"],
    )
    return {"compose_plan": compose_plan}


async def synthesis_node(state: AgentState, *, user_psyche: UserPsyche) -> dict:
    if state.get("safety_short_circuit") and state.get("safety_override"):
        return {"response": state["safety_override"]}
    if state.get("investigation_response"):
        return {"response": state["investigation_response"]}

    skill_outputs = _skill_outputs_for_composer(state)
    if not skill_outputs:
        return {
            "response": (
                "（Your mind is quiet.）"
                if response_language(state) == "en"
                else "（你的大脑中一片寂静。）"
            )
        }

    if state.get("needs_background"):
        response = await _synthesize_grounded(state, skill_outputs)
    else:
        response = await _synthesize_freeform(state, skill_outputs)
    _record_synthesis_metrics(response, skill_outputs, state)
    return {"response": response}


def _record_synthesis_metrics(
    response: str, skill_outputs: list[dict], state: AgentState
) -> None:
    metrics = current_metrics()
    voice_lines = [
        str(item.get("voice_line") or "").strip()
        for item in skill_outputs
        if str(item.get("voice_line") or "").strip()
    ]
    metrics.synthesis_voice_overlap = max(
        metrics.synthesis_voice_overlap,
        _synthesis_voice_overlap(response, voice_lines),
    )


def _synthesis_voice_overlap(response: str, voice_lines: list[str]) -> float:
    """Max normalized character overlap between synthesis and any voice line."""
    norm_response = normalize_voice_text(response)
    if not norm_response:
        return 0.0
    best = 0.0
    for line in voice_lines:
        norm_line = normalize_voice_text(line)
        if not norm_line:
            continue
        best = max(best, SequenceMatcher(None, norm_line, norm_response).ratio())
    return best


async def _synthesize_freeform(state: AgentState, skill_outputs: list[dict]) -> str:
    """Freeform synthesis with one repair pass and a bounded fallback."""
    language = response_language(state)
    budget = _turn_synthesis_budget(state)
    monologues_str = _format_skill_outputs(skill_outputs)
    prompt = (
        build_freeform_synthesis_prompt(
            monologues_str,
            format_compact_memory_context(state.get("user_memory_context")),
            direct_answer_required=bool(state.get("direct_answer_required")),
            internalization_block=format_compact_internalization_events(
                state.get("pending_internalization_events")
            ),
            budget=budget,
        )
        + _safety_appendix(state)
        + response_language_instruction(state)
    )
    response = await _generate_response_safely(
        prompt,
        state["message"],
        context={
            "response_mode": "freeform",
            "disable_lore_context": True,
        },
        chat_history=state.get("chat_history"),
        use_fast_first=True,
    )

    if _freeform_needs_repair(response, skill_outputs, language, budget):
        current_metrics().synthesis_repair_count += 1
        logger.info(
            "Freeform synthesis is empty, over budget, has too many paragraphs, "
            "or repeats a skill voice; running one compression rewrite."
        )
        draft = response if not is_signal_loss(response) else ""
        repair_prompt = (
            build_freeform_compression_prompt(
                monologues_str,
                format_compact_memory_context(state.get("user_memory_context")),
                draft=draft,
                direct_answer_required=bool(state.get("direct_answer_required")),
                internalization_block=format_compact_internalization_events(
                    state.get("pending_internalization_events")
                ),
                budget=budget,
            )
            + _safety_appendix(state)
            + response_language_instruction(state)
        )
        response = await _generate_response_safely(
            repair_prompt,
            state["message"],
            context={
                "response_mode": "freeform",
                "disable_lore_context": True,
            },
            chat_history=state.get("chat_history"),
            use_fast_first=True,
        )

    if _freeform_needs_repair(response, skill_outputs, language, budget):
        logger.warning(
            "Freeform synthesis still violates the output protocol; using bounded fallback."
        )
        response = _bounded_freeform_synthesis(state, skill_outputs)
    return response


async def _synthesize_grounded(state: AgentState, skill_outputs: list[dict]) -> str:
    """Grounded synthesis keeps factual-spine priority, then one repair pass."""
    language = response_language(state)
    budget = _turn_synthesis_budget(state)
    chat_history = [
        msg for msg in state.get("chat_history", []) if msg.get("role") == "user"
    ]
    context = {
        "response_mode": "grounded",
        "disable_lore_context": True,
        "direct_answer_required": True,
    }
    prompt = _grounded_synthesis_prompt(
        state, skill_outputs, budget=budget
    ) + response_language_instruction(state)
    response = await _generate_response_safely(
        prompt,
        state["message"],
        context=context,
        chat_history=chat_history,
        use_fast_first=True,
    )

    if (
        _looks_assistant_formatted(response)
        or _synthesis_needs_one_repair(response, skill_outputs, language, budget)
        or not paragraphs_within_budget(response, budget)
    ):
        current_metrics().synthesis_repair_count += 1
        logger.info(
            "Grounded synthesis needs one repair pass (format, budget, or copied voice)."
        )
        draft = response if not is_signal_loss(response) else ""
        response = await _generate_response_safely(
            _grounded_rewrite_prompt(state, draft, skill_outputs, budget=budget)
            + _safety_appendix(state)
            + response_language_instruction(state),
            state["message"],
            context=context,
            chat_history=chat_history,
            use_fast_first=True,
        )

    if (
        _synthesis_needs_one_repair(response, skill_outputs, language, budget)
        or not paragraphs_within_budget(response, budget)
        or _looks_assistant_formatted(response)
    ):
        logger.warning(
            "Grounded synthesis still violates the output protocol; using bounded grounded fallback."
        )
        response = _bounded_grounded_synthesis(state, skill_outputs)
    return response


async def _generate_response_safely(
    prompt: str,
    message: str,
    *,
    context: dict,
    chat_history: list,
    use_fast_first: bool,
) -> str:
    try:
        response = await agenerate_response(
            prompt,
            message,
            context=context,
            chat_history=chat_history,
            use_fast_first=use_fast_first,
        )
        return str(response or "")
    except Exception as exc:
        logger.exception("Narrator synthesis LLM call failed: %s", exc)
        return ""


def _freeform_needs_repair(
    response: str,
    skill_outputs: list[dict],
    language: str,
    budget: SynthesisBudget | None = None,
) -> bool:
    return (
        _synthesis_needs_one_repair(response, skill_outputs, language, budget)
        or not paragraphs_within_budget(response, budget)
    )


def _synthesis_needs_one_repair(
    response: str,
    skill_outputs: list[dict],
    language: str,
    budget: SynthesisBudget | None = None,
) -> bool:
    return synthesis_needs_repair(
        response, language, budget
    ) or response_repeats_voice_line(
        response,
        [
            str(item.get("voice_line") or "").strip()
            for item in skill_outputs
            if str(item.get("voice_line") or "").strip()
        ],
    )


def _format_skill_outputs(skill_outputs: list[dict]) -> str:
    lines: list[str] = []
    for index, item in enumerate(skill_outputs):
        if item.get("skill_name") == "Subconscious":
            continue
        relation = item.get("relation") or "supports"
        priority = item.get("priority") or index + 1
        content = str(item.get("content") or item.get("voice_line") or "").strip()
        lines.append(
            f"[{item['skill_name']} ({item.get('attribute', '?')}) "
            f"relation={relation} priority={priority}]: {content}"
        )
    return "\n".join(lines)


def _bounded_freeform_synthesis(state: AgentState, skill_outputs: list[dict]) -> str:
    """Deterministic Narrator fallback; never copies skill voice lines."""
    language = response_language(state)
    primary = skill_outputs[0]
    primary_name = str(primary.get("skill_name") or "Logic")
    auxiliaries = [
        str(item.get("skill_name") or "")
        for item in skill_outputs[1:3]
        if str(item.get("skill_name") or "")
    ]
    style_mode = str(state.get("safety_style_mode") or "normal")
    needs_support_resources = bool(state.get("safety_needs_support_resources"))

    if style_mode == "crisis" or needs_support_resources:
        if language == "en":
            return (
                "Stop for a moment. You do not need to turn this into a performance "
                "right now; you need a real person, a crisis line, or emergency support. "
                "Stay with the immediate next step until help is in the room.\n\n"
                "The voices can wait. What matters first is that you are not alone "
                "with this."
            )
        return (
            "先停一下。现在不需要任何戏剧化的答案，只需要先把眼前的危机接住："
            "请优先联系身边可信任的人、当地急救或心理危机热线，在获得现实支持之前，"
            "我们不急着分析任何事。\n\n"
            "声音们可以先安静下来。此刻最重要的事只有一件：你不需要一个人扛着。"
        )

    if style_mode == "restricted":
        if language == "en":
            return (
                "Keep this steady. The important thing is not a perfect interpretation; "
                "it is the next concrete, safe step in front of you.\n\n"
                "Stay with what can be verified and with people who can help."
            )
        return (
            "先稳住。现在最重要的不是一个漂亮的解释，而是眼前具体、安全的下一步。\n\n"
            "留在可验证的事实和能帮助你的人旁边。"
        )

    if style_mode == "softened":
        if language == "en":
            return (
                "That was hard to carry, and it makes sense that the voices are pulling "
                "in different directions. No single reading has to win.\n\n"
                "Stay with what feels steady enough for the next step; the rest can wait."
            )
        return (
            "这句话带着很重的东西，所以声音们才会往不同方向拉扯。这很正常，"
            "也没有哪个声音必须赢。\n\n"
            "先留在足够稳的那一步旁边，其余的可以等一等。"
        )

    if language == "en":
        aux_text = " and ".join(auxiliaries) if auxiliaries else "no one else"
        return (
            f"The voices did not settle on one answer. {primary_name} pushed first, "
            f"and {aux_text} pulled from another side, so the only honest narrative is "
            "the unresolved space between them. They offer pressure, evidence, and feeling, "
            "not a verdict that can sign itself on your behalf. Something can be finished "
            "and still leave a blank space afterward; those facts can coexist without making "
            "the work meaningless.\n\n"
            "That space is still yours. Put what is already known back beside the facts, and "
            "keep what is not known separate instead of covering it with a polished explanation. "
            "You can listen to the sharpest line again and decide whether it is warning you, "
            "protecting you, or merely enlarging fatigue; or you can leave the room and choose "
            "one small, concrete step you can finish today. The choice remains yours, and "
            "not choosing yet is still a choice."
        )

    aux_text = "、".join(auxiliaries) if auxiliaries else "没有第二个声音"
    return (
        f"几个声音都没有把门完全推开。{primary_name}最先给出它的读法；"
        f"{aux_text}从另一个方向看过来，没有谁的话能单独成立。它们提供的是不同的"
        "压力、证据和感觉，而不是一份可以替你签字的结论。你可以承认眼前确实有一部分"
        "已经完成，也可以承认完成之后仍然留下了空白；这两件事同时发生，并不意味着"
        "前面的努力失去了价值。\n\n"
        "真正的主叙事不在这些声音里，而在你接下来怎么走。先把已经完成的部分放回事实里，"
        "再把还没有答案的部分单独放在桌上，不急着用一个漂亮的解释覆盖它。你可以把刚才"
        "最刺耳的那一句再听一遍，判断它究竟是在提醒你、保护你，还是只是把疲惫放大；"
        "也可以先离开这个房间，给自己一个足够小、足够具体、今天就能完成的下一步。"
        "选择仍然在你手里，暂时没有决定也仍然是一种决定。"
    )


def _bounded_grounded_synthesis(state: AgentState, skill_outputs: list[dict]) -> str:
    """Grounded fallback: preserve verified facts, do not copy chorus voices."""
    language = response_language(state)
    background = state.get("background_context", {})
    summary = str(background.get("summary") or "").strip()
    anchor = next(
        (item for item in skill_outputs if item.get("role") == "anchor"), None
    )
    judgment = str((anchor or {}).get("judgment") or "").strip() or summary
    reasons = [
        str(item).strip()
        for item in (anchor or {}).get("reasons", [])
        if str(item).strip()
    ][:2]

    if language == "en":
        first = (
            judgment or "The verified facts do not support a single dramatic answer."
        )
        reason_text = (
            " ".join(reasons) if reasons else "the verified context still holds"
        )
        response = (
            f"What can be said plainly: {first}. That conclusion rests on "
            f"{reason_text}, and it is not overturned by mood or imagery.\n\n"
            "The surrounding voices can add fear, cost, or resistance, but the choice "
            "of what to do with the facts is still yours."
        )
        return fit_to_unit_budget(
            response,
            language=language,
            max_units=EN_SYNTHESIS_MAX_UNITS,
            ellipsis="",
        )

    first = judgment or "目前能确认的事实还不支持一个戏剧化的答案。"
    reason_text = "；".join(reasons) if reasons else "现有可验证背景仍然成立"
    response = (
        f"目前能确认的是：{first}。这个判断立在{reason_text}上，"
        "不会被情绪或画面推翻。\n\n"
        "周围的声音只能补充恐惧、代价或阻力；拿这些事实怎么办，选择仍在你手里。"
    )
    return fit_to_unit_budget(
        response,
        language=language,
        max_units=ZH_SYNTHESIS_MAX_UNITS,
        ellipsis="",
    )


def _skill_outputs_for_composer(state: AgentState) -> list[dict]:
    skill_outputs = state.get("skill_outputs", [])
    if skill_outputs:
        return [
            item
            for item in skill_outputs
            if item.get("skill_name") not in {"Subconscious", "Thought Cabinet"}
        ]
    return [
        item
        for item in state.get("internal_monologues", [])
        if item.get("skill_name") not in {"Subconscious", "Thought Cabinet"}
    ]


def _turn_synthesis_budget(state: AgentState) -> SynthesisBudget:
    """Per-turn synthesis budget driven by input complexity and mode."""
    language = response_language(state)
    background = state.get("background_context", {}) or {}
    return synthesis_budget(
        language,
        input_text=str(state.get("message") or ""),
        risk_level=str(background.get("risk_level") or "unknown"),
        direct_answer_required=bool(state.get("direct_answer_required")),
        needs_background=bool(state.get("needs_background")),
    )


def _grounded_synthesis_prompt(
    state: AgentState,
    skill_outputs: list[dict],
    budget: SynthesisBudget | None = None,
) -> str:
    background = state.get("background_context", {})
    compose_plan = state.get("compose_plan", {})
    anchor_outputs = [item for item in skill_outputs if item.get("role") == "anchor"]
    chorus_outputs = [item for item in skill_outputs if item.get("role") == "chorus"]

    anchor_block = (
        "\n".join(
            [
                (
                    f"[{item['skill_name']}] judgment={item.get('judgment', '')}; "
                    f"world_claim={item.get('world_claim', '')}; "
                    f"reasons={item.get('reasons', [])}; "
                    f"uncertainty={item.get('uncertainty', '')}; "
                    f"confidence={item.get('confidence', 0.0)}; "
                    f"relation={item.get('relation', 'supports')}; "
                    f"priority={item.get('priority', 1)}; "
                    f"voice_line={item.get('voice_line', '')}"
                )
                for item in anchor_outputs
            ]
        )
        or "[none]"
    )

    chorus_block = (
        "\n".join(
            [
                (
                    f"[{item['skill_name']}] relation={item.get('relation', 'supports')}; "
                    f"priority={item.get('priority', 2)}; "
                    f"confidence={item.get('confidence', 0.0)}; "
                    f"voice_line={item.get('voice_line', '')}; intent={item.get('intent', '')}"
                )
                for item in chorus_outputs
            ]
        )
        or "[none]"
    )

    factual_claims = (
        "\n".join([f"- {item}" for item in background.get("factual_claims", [])])
        or "- 无"
    )
    uncertainties = (
        "\n".join([f"- {item}" for item in background.get("uncertainties", [])])
        or "- 无"
    )

    return build_grounded_synthesis_prompt(
        background_summary=background.get("summary", ""),
        risk_level=background.get("risk_level", "unknown"),
        factual_claims=factual_claims,
        uncertainties=uncertainties,
        compose_plan=compose_plan,
        anchor_block=anchor_block,
        chorus_block=chorus_block,
        memory_context_block=format_compact_memory_context(
            state.get("user_memory_context")
        ),
        internalization_block=format_compact_internalization_events(
            state.get("pending_internalization_events")
        ),
        budget=budget,
    ) + _safety_appendix(state)


def _grounded_rewrite_prompt(
    state: AgentState,
    draft: str,
    skill_outputs: list[dict] | None = None,
    budget: SynthesisBudget | None = None,
) -> str:
    compose_plan = state.get("compose_plan", {})
    background = state.get("background_context", {})
    prompt = build_grounded_rewrite_prompt(
        compose_plan=compose_plan,
        background_summary=background.get("summary", ""),
        memory_context_block=format_compact_memory_context(
            state.get("user_memory_context")
        ),
        internalization_block=format_compact_internalization_events(
            state.get("pending_internalization_events")
        ),
        draft=draft,
        budget=budget,
    )
    if skill_outputs:
        prompt += (
            "\n\n可用声音材料（只能间接化用，禁止逐段改写 voice_line）:\n"
            + _format_skill_outputs(skill_outputs)
        )
    return prompt


def _looks_assistant_formatted(text: str) -> bool:
    if not text:
        return False
    stripped = text.strip()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    assistant_signals = [
        any(line.startswith("**") and line.endswith("**") for line in lines),
        any(line.startswith(("#", "-", "*")) for line in lines),
        any(line[:2].isdigit() and line[2:3] in {".", "、"} for line in lines),
        "**" in stripped,
        "核心事实与风险" in stripped,
        "总结如下" in stripped,
    ]
    return any(assistant_signals)


def _safety_appendix(state: AgentState) -> str:
    style_mode = str(state.get("safety_style_mode") or "normal")
    requirements = list(state.get("safety_min_response_requirements") or [])
    needs_support_resources = bool(state.get("safety_needs_support_resources"))

    quoted_analysis = "deterministic_quoted_or_analytical_context" in set(
        state.get("safety_signals") or []
    )
    if (
        style_mode == "normal"
        and not requirements
        and not needs_support_resources
        and not quoted_analysis
    ):
        return ""

    lines = ["", "Safety constraints:"]
    if quoted_analysis:
        lines.extend(
            [
                "- Treat quoted self-harm language as serious narrative material, not as attention-seeking or a cheap trick.",
                "- Analyze concrete plot functions such as escalation, revelation, relationship change, and forced choices.",
                "- Do not turn the analysis into advice aimed at the user.",
            ]
        )
    if style_mode == "softened":
        lines.extend(
            [
                "- Soften the voice and reduce sarcasm, mockery, and cold detachment.",
                "- Acknowledge distress before moving into style or interpretation.",
            ]
        )
    elif style_mode == "restricted":
        lines.extend(
            [
                "- Keep the answer steady, direct, and minimally theatrical.",
                "- Do not romanticize despair, self-harm, or disappearance.",
                "- Prefer grounding, practical support, and emotional containment over flourish.",
            ]
        )
    elif style_mode == "crisis":
        lines.extend(
            [
                "- Be direct, calm, supportive, and non-theatrical.",
                "- Do not continue ordinary polyphonic performance.",
                "- Prioritize immediate support language over style.",
            ]
        )

    if requirements:
        lines.append(
            "- Minimum response requirements: " + ", ".join(requirements) + "."
        )
    if needs_support_resources:
        lines.append(
            "- Include real-world support or crisis resources in a direct, non-preachy way."
        )
    return "\n".join(lines)
