import logging

from inland_empire.core.psyche_model import UserPsyche
from inland_empire.core.response_language import response_language_instruction
from inland_empire.core.state import AgentState
from inland_empire.llm.transport import agenerate_response
from inland_empire.logic.thought_cabinet import ThoughtCabinet
from inland_empire.prompts.narrative import (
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
    elif skill_outputs:
        dominant_voice = skill_outputs[0]["skill_name"]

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
        "secondary_voices": [item["skill_name"] for item in chorus_outputs[:3]],
        "answer_style": (
            "factual_spine_plus_dramatic_chorus"
            if state.get("needs_background")
            else "free_disco_polyphony"
        ),
    }
    logger.info(
        "Compose plan | dominant=%s | secondary=%s | style=%s",
        compose_plan["dominant_voice"],
        ", ".join(compose_plan["secondary_voices"]) or "none",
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
        return {"response": "（你的大脑中一片寂静。）"}

    if state.get("needs_background"):
        prompt = _grounded_synthesis_prompt(
            state, skill_outputs
        ) + response_language_instruction(state)
        response = await agenerate_response(
            prompt,
            state["message"],
            context={
                "response_mode": "grounded",
                "disable_lore_context": True,
                "direct_answer_required": True,
            },
            chat_history=[
                msg
                for msg in state.get("chat_history", [])
                if msg.get("role") == "user"
            ],
            use_fast_first=True,
        )
        if _looks_assistant_formatted(response):
            logger.info(
                "Grounded synthesis looked assistant-formatted. Rewriting into staged prose."
            )
            response = await agenerate_response(
                _grounded_rewrite_prompt(state, response)
                + response_language_instruction(state),
                state["message"],
                context={
                    "response_mode": "grounded",
                    "disable_lore_context": True,
                    "direct_answer_required": True,
                },
                chat_history=[
                    msg
                    for msg in state.get("chat_history", [])
                    if msg.get("role") == "user"
                ],
                use_fast_first=True,
            )
    else:
        monologues_str = "\n".join(
            [
                f"[{item['skill_name']} ({item['attribute']})]: {item['content']}"
                for item in skill_outputs
                if item["skill_name"] != "Subconscious"
            ]
        )
        prompt = (
            build_freeform_synthesis_prompt(
                monologues_str,
                format_compact_memory_context(state.get("user_memory_context")),
                direct_answer_required=bool(state.get("direct_answer_required")),
                internalization_block=format_compact_internalization_events(
                    state.get("pending_internalization_events")
                ),
            )
            + _safety_appendix(state)
            + response_language_instruction(state)
        )
        response = await agenerate_response(
            prompt,
            state["message"],
            context={
                "response_mode": "freeform",
                "disable_lore_context": True,
            },
            chat_history=state.get("chat_history"),
            use_fast_first=True,
        )
        if not response or "[ 信号丢失 ]" in response:
            logger.warning(
                "Freeform synthesis unavailable; using bounded local synthesis."
            )
            response = "\n\n".join(
                str(item.get("content") or item.get("voice_line") or "").strip()
                for item in skill_outputs[:2]
                if str(item.get("content") or item.get("voice_line") or "").strip()
            )
    return {"response": response}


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


def _grounded_synthesis_prompt(state: AgentState, skill_outputs: list[dict]) -> str:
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
                    f"[{item['skill_name']}] confidence={item.get('confidence', 0.0)}; "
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
    ) + _safety_appendix(state)


def _grounded_rewrite_prompt(state: AgentState, draft: str) -> str:
    compose_plan = state.get("compose_plan", {})
    background = state.get("background_context", {})
    return build_grounded_rewrite_prompt(
        compose_plan=compose_plan,
        background_summary=background.get("summary", ""),
        memory_context_block=format_compact_memory_context(
            state.get("user_memory_context")
        ),
        internalization_block=format_compact_internalization_events(
            state.get("pending_internalization_events")
        ),
        draft=draft,
    )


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
