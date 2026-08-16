import asyncio
import json
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from inland_empire.config import dynamic_lore_rag_enabled
from inland_empire.core.dice import DiceRoll
from inland_empire.core.output_contract import (
    CONTRAST_RELATION,
    ECHO_RELATION,
    SUPPORT_RELATION,
    count_units,
    fit_voice_to_budget,
    normalize_voice_relation,
    voice_over_budget,
    voice_priority,
)
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.core.response_language import (
    response_language,
    response_language_instruction,
)
from inland_empire.core.state import AgentState, InternalMonologue
from inland_empire.llm.structured import agenerate_structured, agenerate_with_tools
from inland_empire.logic.skills_router import (
    background_anchor_skills,
    background_chorus_skills,
    route_skills,
)
from inland_empire.logic.weather import get_weather_and_time
from inland_empire.lore.lore_store import LoreStore
from inland_empire.persona.skills_library import get_skill_definition
from inland_empire.prompts.cognition import (
    build_failed_freeform_skill_prompt,
    build_freeform_persona_prompt,
    build_grounded_skill_retry_prompt,
    build_grounded_skill_system_prompt,
    format_compact_internalization_events,
    format_compact_memory_context,
    grounded_role_prompt,
)
from inland_empire.utils.tools import logical_calculator

logger = logging.getLogger(__name__)

DISTRESS_BLOCKED_SKILLS = {
    "Authority",
    "Drama",
    "Electrochemistry",
    "Half Light",
    "Volition",
}
HIGH_RISK_ALLOWED_SKILLS = {
    "Composure",
    "Empathy",
    "Encyclopedia",
    "Endurance",
    "Logic",
    "Shivers",
    "Volition",
}


class AnchorSkillOutput(BaseModel):
    confidence: float = Field(description="0.0-1.0。对当前输出把握的主观置信度。")
    world_claim: str = Field(description="该技能愿意承认的世界事实。没有则留空。")
    judgment: str = Field(description="明确判断。没有则留空。")
    reasons: list[str] = Field(
        default_factory=list,
        description="支撑判断的原因列表，最多 3 条。",
    )
    uncertainty: str = Field(description="仍然存在的不确定性。没有则留空。")
    voice_line: str = Field(
        description="以该技能口吻说出的、可直接发到中文评论区的中等长度评论；贴住原帖内容，控制在 50–120 个中文字符，通常 2–3 句。"
    )
    intent: str = Field(description="这一段话背后的隐藏动机。")
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="与主叙事声音的关系：supports、contrasts 或 echoes。",
    )
    priority: int = Field(
        default=1, ge=1, le=3, description="叙事优先级：1 为主声音，2/3 为辅助声音。"
    )


class ChorusSkillOutput(BaseModel):
    confidence: float = Field(description="0.0-1.0。对当前情绪表达的主观置信度。")
    voice_line: str = Field(
        description="以该技能口吻说出的、可直接发到中文评论区的中等长度评论；贴住原帖内容，控制在 50–120 个中文字符，通常 2–3 句。"
    )
    intent: str = Field(description="这一段话背后的隐藏动机。")
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="与主叙事声音的关系：supports、contrasts 或 echoes。",
    )
    priority: int = Field(
        default=2, ge=1, le=3, description="叙事优先级：1 为主声音，2/3 为辅助声音。"
    )
    emotional_function: str = Field(
        description="该声音承担的情绪功能，例如恐惧、诱惑、场景化、挑战。"
    )


class FreeformSkillOutput(BaseModel):
    confidence: float = Field(description="0.0-1.0。对当前输出把握的主观置信度。")
    world_claim: str = Field(description="该技能愿意承认的世界事实。没有则留空。")
    judgment: str = Field(description="明确判断。没有则留空。")
    reasons: list[str] = Field(
        default_factory=list,
        description="支撑判断的原因列表。没有则返回空数组。",
    )
    uncertainty: str = Field(description="仍然存在的不确定性。没有则留空。")
    voice_line: str = Field(
        description="以该技能口吻说出的、可直接发到中文评论区的中等长度评论；贴住原帖内容，控制在 50–120 个中文字符，通常 2–3 句。"
    )
    intent: str = Field(description="这一段话背后的隐藏动机。")
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="与主叙事声音的关系：supports、contrasts 或 echoes。",
    )
    priority: int = Field(
        default=2, ge=1, le=3, description="叙事优先级：1 为主声音，2/3 为辅助声音。"
    )


class EnglishAnchorSkillOutput(BaseModel):
    confidence: float = Field(description="Subjective confidence from 0.0 to 1.0.")
    world_claim: str = Field(description="A supported claim about the world, or empty.")
    judgment: str = Field(description="A clear judgment, or empty.")
    reasons: list[str] = Field(
        default_factory=list, description="Up to three supporting reasons."
    )
    uncertainty: str = Field(description="Remaining uncertainty, or empty.")
    voice_line: str = Field(
        description="A medium-length English voice line in this skill's voice (30–70 words), grounded in the user's specific input."
    )
    intent: str = Field(
        description="The hidden motive behind this response, in English."
    )
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="Relation to the main narrative voice: supports, contrasts, or echoes.",
    )
    priority: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Narrative priority: 1 primary, 2/3 auxiliary.",
    )


class EnglishChorusSkillOutput(BaseModel):
    confidence: float = Field(description="Subjective confidence from 0.0 to 1.0.")
    voice_line: str = Field(
        description="A medium-length English voice line in this skill's voice (30–70 words), grounded in the user's specific input."
    )
    intent: str = Field(
        description="The hidden motive behind this response, in English."
    )
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="Relation to the main narrative voice: supports, contrasts, or echoes.",
    )
    priority: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Narrative priority: 1 primary, 2/3 auxiliary.",
    )
    emotional_function: str = Field(
        description="The emotional function of this voice, in English."
    )


class EnglishFreeformSkillOutput(BaseModel):
    confidence: float = Field(description="Subjective confidence from 0.0 to 1.0.")
    world_claim: str = Field(description="A supported claim about the world, or empty.")
    judgment: str = Field(description="A clear judgment, or empty.")
    reasons: list[str] = Field(
        default_factory=list, description="Supporting reasons, or an empty list."
    )
    uncertainty: str = Field(description="Remaining uncertainty, or empty.")
    voice_line: str = Field(
        description="A medium-length English voice line in this skill's voice (30–70 words), grounded in the user's specific input."
    )
    intent: str = Field(
        description="The hidden motive behind this response, in English."
    )
    relation: Literal["supports", "contrasts", "echoes"] = Field(
        default="supports",
        description="Relation to the main narrative voice: supports, contrasts, or echoes.",
    )
    priority: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Narrative priority: 1 primary, 2/3 auxiliary.",
    )


async def route_skills_node(state: AgentState, *, user_psyche: UserPsyche) -> dict:
    if state["safety_triggered"]:
        logger.info("Safety triggered, forcing skills: Volition, Empathy")
        return {
            "anchor_skills": ["Volition"],
            "chorus_skills": ["Empathy"],
            "active_skills": ["Volition", "Empathy"],
        }

    if state.get("needs_background"):
        anchor_skills = _select_anchor_skills(state)
        chorus_skills = _select_chorus_skills(state)
        anchor_skills, chorus_skills = _apply_safety_skill_policy(
            anchor_skills=anchor_skills,
            chorus_skills=chorus_skills,
            state=state,
        )
        anchor_skills, chorus_skills = _finalize_voice_roster(
            anchor_skills, chorus_skills
        )
        active_skills = _dedupe(anchor_skills + chorus_skills)
        logger.info(
            "Background-aware routing | anchors=%s | chorus=%s | active=%s",
            ", ".join(anchor_skills) or "none",
            ", ".join(chorus_skills) or "none",
            ", ".join(active_skills) or "none",
        )
        return {
            "anchor_skills": anchor_skills,
            "chorus_skills": chorus_skills,
            "active_skills": active_skills,
        }

    skills = await route_skills(
        user_psyche,
        state["message"],
        chat_history=state.get("chat_history"),
        user_memory_context=state.get("user_memory_context"),
    )
    routed_chorus = list(skills or ["Logic"])

    # Voice-roster protocol: one primary, two auxiliary, with safety-required
    # voices (resonance / forced Volition) promoted before the generic tail.
    resonated = state.get("resonated_skill")
    forced_volition = state.get("forced_volition")
    priority_voices: list[str] = []
    if resonated:
        priority_voices.append(resonated)
    if forced_volition and "Volition" not in priority_voices:
        priority_voices.append("Volition")
    chorus_skills = _dedupe(priority_voices + routed_chorus)

    anchor_skills, chorus_skills = _apply_safety_skill_policy(
        anchor_skills=[],
        chorus_skills=chorus_skills,
        state=state,
    )
    anchor_skills, chorus_skills = _finalize_voice_roster(anchor_skills, chorus_skills)
    active_skills = _dedupe(anchor_skills + chorus_skills)
    logger.info("Free routing | active=%s", ", ".join(active_skills))
    return {
        "anchor_skills": anchor_skills,
        "chorus_skills": chorus_skills,
        "active_skills": active_skills,
    }


async def _simulate_skill(
    skill_name: str,
    state: AgentState,
    user_psyche: UserPsyche,
    observations: str = "",
    priority: int | None = None,
) -> InternalMonologue:
    skill_def = get_skill_definition(skill_name)
    base_effective_level = user_psyche.get_skill_level(skill_name)
    role = _skill_role(skill_name, state)

    is_resonated = state.get("resonated_skill") == skill_name
    adv_modifier = 3 if is_resonated else 0
    roll = DiceRoll(modifier=base_effective_level + adv_modifier, threshold=10)
    grounded_mode = bool(state.get("needs_background"))
    language = response_language(state)
    dice_text = str(roll)
    if is_resonated:
        dice_text += " [ resonance +3 ]" if language == "en" else " [ 共鸣 +3 ]"
    voice_priority = _resolve_voice_priority(skill_name, state, role, priority)
    voice_relation = _resolve_voice_relation(skill_name, voice_priority)
    context = {
        "state": state.get("agent_mode", "conversation"),
        "observations": observations,
        "response_mode": state.get("response_mode"),
        "direct_answer_required": state.get("direct_answer_required"),
        "disable_lore_context": True
        if not grounded_mode
        else state.get("disable_lore_context"),
        "background_context": state.get("background_context", {}),
        "memory_context": format_compact_memory_context(
            state.get("user_memory_context")
        ),
        "internalization_block": format_compact_internalization_events(
            state.get("pending_internalization_events")
        ),
    }

    original_lore = ""
    try:
        if grounded_mode:
            result = await _simulate_grounded_skill(
                skill_name=skill_name,
                role=role,
                state=state,
                context=context,
                roll=roll,
                voice_relation=voice_relation,
                voice_priority=voice_priority,
            )
        else:
            result, original_lore = await _simulate_freeform_skill(
                skill_name=skill_name,
                state=state,
                context=context,
                roll=roll,
                voice_relation=voice_relation,
                voice_priority=voice_priority,
            )
    except Exception as exc:
        logger.exception(
            "Skill %s simulation failed; using bounded fallback. Error: %s",
            skill_name,
            exc,
        )
        result = _bounded_skill_fallback(
            skill_name=skill_name,
            role=role,
            state=state,
            roll=roll,
            grounded_mode=grounded_mode,
        )

    result = _sanitize_skill_result(
        skill_name=skill_name,
        role=role,
        result=result,
        grounded_mode=grounded_mode,
    )
    if not _skill_result_has_voice_payload(result, role):
        logger.warning(
            "Skill %s returned an empty payload; using bounded fallback.",
            skill_name,
        )
        result = _sanitize_skill_result(
            skill_name=skill_name,
            role=role,
            result=_bounded_skill_fallback(
                skill_name=skill_name,
                role=role,
                state=state,
                roll=roll,
                grounded_mode=grounded_mode,
            ),
            grounded_mode=grounded_mode,
        )

    confidence = _normalize_confidence(
        result.get("confidence"), roll.success, grounded_mode
    )
    world_claim = (result.get("world_claim") or "").strip()
    judgment = (result.get("judgment") or "").strip()
    reasons = [
        str(item).strip() for item in result.get("reasons", []) if str(item).strip()
    ]
    uncertainty = (result.get("uncertainty") or "").strip()
    voice_line = (result.get("voice_line") or "").strip()
    if voice_over_budget(voice_line, language):
        logger.warning(
            "Skill %s voice_line exceeded budget (%s); fitting at backend boundary.",
            skill_name,
            language,
        )
        voice_line = fit_voice_to_budget(voice_line, language)
    emotional_function = (result.get("emotional_function") or "").strip()
    content = _build_display_content(
        role=role,
        judgment=judgment,
        world_claim=world_claim,
        reasons=reasons,
        uncertainty=uncertainty,
        voice_line=voice_line,
        language=language,
    )

    return {
        "skill_name": skill_name,
        "attribute": skill_def.attribute,
        "dice_roll": dice_text,
        "passed": roll.success,
        "content": content,
        "intent": result.get("intent", "None"),
        "original_lore": original_lore,
        "role": role,
        "relation": voice_relation,
        "priority": voice_priority,
        "confidence": confidence,
        "world_claim": world_claim,
        "judgment": judgment,
        "reasons": reasons,
        "uncertainty": uncertainty,
        "voice_line": voice_line,
        "emotional_function": emotional_function,
    }


async def execute_skills_node(state: AgentState, *, user_psyche: UserPsyche) -> dict:
    # Protocol cap happens before generation (not by deleting completed voices):
    # one primary voice plus at most two auxiliary voices per turn.
    active_skills = _dedupe(list(state.get("active_skills", [])))[:3]

    if "deterministic_quoted_or_analytical_context" in set(
        state.get("safety_signals") or []
    ):
        # Do not let a failed persona roll turn quoted self-harm into mockery or
        # second-person crisis language. Preserve polyphony with bounded,
        # editorial voices; the OpenRouter synthesis call still writes the answer.
        safe_voices = [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "dice_roll": "[Editorial guard] -> SUCCESS",
                "passed": True,
                "content": "这句台词把隐性的内部危机变成其他角色无法忽视的外部事件，迫使关系和行动立刻改变。",
                "intent": "分析情节因果",
                "original_lore": "",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "confidence": 1.0,
                "world_claim": "",
                "judgment": "",
                "reasons": [],
                "uncertainty": "具体作用仍取决于上下文和铺垫。",
                "voice_line": "它将隐性冲突外化，迫使其他角色作出选择；这比任何内心独白都更直接地改变了关系的走向。被说出口的那一刻，它就已经不再只是内部危机。",
                "emotional_function": "commentary",
            },
            {
                "skill_name": "Empathy",
                "attribute": "Psyche",
                "dice_roll": "[Editorial guard] -> SUCCESS",
                "passed": True,
                "content": "它揭示角色已越过普通痛苦的阈值，也检验周围人物是否倾听、回避或介入。",
                "intent": "呈现人物代价",
                "original_lore": "",
                "role": "chorus",
                "relation": "echoes",
                "priority": 2,
                "confidence": 1.0,
                "world_claim": "",
                "judgment": "",
                "reasons": [],
                "uncertainty": "",
                "voice_line": "这既是角色的暴露，也是关系的压力测试；周围人物会倾听、回避还是介入，将决定这段情节的重量。代价被看见，情节才真正开始要求回应。",
                "emotional_function": "human_cost",
            },
        ]
        return {"internal_monologues": safe_voices, "skill_outputs": safe_voices}

    if not active_skills:
        logger.info("No active skills for this turn.")
        return {"internal_monologues": [], "skill_outputs": []}

    if len(state.get("active_skills", [])) > 3:
        logger.warning(
            "active_skills exceeded the 1+2 voice roster; generating only the first 3."
        )
    logger.info(
        "Executing skills | anchors=%s | chorus=%s",
        ", ".join(state.get("anchor_skills", [])) or "none",
        ", ".join(state.get("chorus_skills", [])) or "none",
    )
    tasks = [_simulate_skill(s, state, user_psyche) for s in active_skills]
    monologues = await asyncio.gather(*tasks)
    logger.info("Generated %s structured skill outputs.", len(monologues))
    return {"internal_monologues": list(monologues), "skill_outputs": list(monologues)}


async def _simulate_grounded_skill(
    *,
    skill_name: str,
    role: str,
    state: AgentState,
    context: dict,
    roll: DiceRoll,
    voice_relation: str = "supports",
    voice_priority: int = 2,
) -> dict:
    skill_def = get_skill_definition(skill_name)
    background_context = state.get("background_context", {})
    factual_claims = background_context.get("factual_claims", [])
    uncertainties = background_context.get("uncertainties", [])
    background_summary = background_context.get("summary", "")
    risk_level = background_context.get("risk_level", "unknown")

    facts_block = "\n".join([f"- {item}" for item in factual_claims]) or "- 无"
    uncertainty_block = "\n".join([f"- {item}" for item in uncertainties]) or "- 无"

    role_prompt = grounded_role_prompt(skill_name, role, roll.success)
    environment_json = ""

    if skill_name == "Shivers":
        weather_data = await get_weather_and_time(
            state.get("env_context", {}).get("city", "")
        )
        environment_json = json.dumps(weather_data, ensure_ascii=False)

    system_prompt = build_grounded_skill_system_prompt(
        skill_name=skill_def.name,
        role=role,
        role_prompt=role_prompt,
        background_summary=background_summary,
        risk_level=risk_level,
        facts_block=facts_block,
        uncertainty_block=uncertainty_block,
        memory_context_block=context.get("memory_context", ""),
        environment_json=environment_json,
        internalization_block=context.get("internalization_block", ""),
        voice_relation=voice_relation,
        voice_priority=voice_priority,
    ) + response_language_instruction(state)

    if response_language(state) == "en":
        schema = (
            EnglishAnchorSkillOutput if role == "anchor" else EnglishChorusSkillOutput
        )
    else:
        schema = AnchorSkillOutput if role == "anchor" else ChorusSkillOutput
    chat_history = [
        msg for msg in state.get("chat_history", []) if msg.get("role") == "user"
    ]
    result = await agenerate_structured(
        system_prompt,
        state["message"],
        schema,
        context,
        chat_history,
        use_fast_first=True,
    )

    if role == "anchor" and state.get("direct_answer_required"):
        judgment = str((result or {}).get("judgment") or "").strip()
        if not judgment:
            logger.warning(
                "Anchor skill %s omitted judgment in grounded mode. Retrying once.",
                skill_name,
            )
            retry_prompt = build_grounded_skill_retry_prompt(system_prompt)
            result = await agenerate_structured(
                retry_prompt,
                state["message"],
                schema,
                context,
                chat_history,
                use_fast_first=True,
            )
            judgment = str((result or {}).get("judgment") or "").strip()
            if not judgment:
                fallback_judgment = _fallback_anchor_judgment(background_context)
                if fallback_judgment:
                    logger.warning(
                        "Anchor skill %s still omitted judgment after retry. "
                        "Using background fallback.",
                        skill_name,
                    )
                    result = dict(result or {})
                    result["judgment"] = fallback_judgment

    return result


async def _simulate_freeform_skill(
    *,
    skill_name: str,
    state: AgentState,
    context: dict,
    roll: DiceRoll,
    voice_relation: str = "supports",
    voice_priority: int = 2,
) -> tuple[dict, str]:
    skill_def = get_skill_definition(skill_name)
    check_status = "成功" if roll.success else "失败"
    original_lore = ""
    if dynamic_lore_rag_enabled():
        try:
            lore_store = LoreStore()
            rag_matches = lore_store.query(
                skill_en=skill_name,
                user_message=state["message"],
                check_result=check_status,
                n=3,
            )
            original_lore = (
                "\n---\n".join(m["dialogue"] for m in rag_matches)
                if rag_matches
                else ""
            )
        except Exception as exc:
            logger.warning(
                "Lore lookup failed for freeform skill %s; continuing without lore context: %s",
                skill_name,
                exc,
            )

    combined_prompt = build_freeform_persona_prompt(
        original_lore=original_lore,
        skill_system_prompt=skill_def.system_prompt,
        memory_context_block=context.get("memory_context", ""),
        internalization_block=context.get("internalization_block", ""),
        voice_relation=voice_relation,
        voice_priority=voice_priority,
    ) + response_language_instruction(state)
    freeform_schema = (
        EnglishFreeformSkillOutput
        if response_language(state) == "en"
        else FreeformSkillOutput
    )

    if (
        roll.success
        and skill_name == "Logic"
        and _should_use_logic_tools(state["message"])
    ):
        result = await agenerate_with_tools(
            combined_prompt,
            state["message"],
            [logical_calculator],
            freeform_schema,
            context,
            state.get("chat_history"),
            use_fast_first=True,
        )
    else:
        if roll.success:
            system_prompt = combined_prompt
        else:
            system_prompt = build_failed_freeform_skill_prompt(
                skill_def.name,
                skill_def.system_prompt,
                context.get("memory_context", ""),
                original_lore,
                internalization_block=context.get("internalization_block", ""),
                voice_relation=voice_relation,
                voice_priority=voice_priority,
            ) + response_language_instruction(state)
        result = await agenerate_structured(
            system_prompt,
            state["message"],
            freeform_schema,
            context,
            state.get("chat_history"),
            use_fast_first=True,
        )
        if _needs_freeform_model_retry(result):
            logger.warning(
                "Freeform skill %s returned empty payload; using bounded local fallback.",
                skill_name,
            )
            result = _bounded_freeform_fallback(
                skill_name, state["message"], roll, response_language(state)
            )
        if _is_social_comment_request(state):
            retry_schema = freeform_schema
            for _attempt in range(2):
                if not _needs_freeform_length_retry(result, response_language(state)):
                    break
                logger.warning(
                    "Freeform skill %s returned a short social comment; retrying for length only.",
                    skill_name,
                )
                result = await agenerate_structured(
                    _build_freeform_length_retry_prompt(
                        system_prompt,
                        str((result or {}).get("voice_line") or ""),
                        language=response_language(state),
                    ),
                    state["message"],
                    retry_schema,
                    context,
                    state.get("chat_history"),
                    use_fast_first=False,
                )
    return result, original_lore


def _bounded_freeform_fallback(
    skill_name: str, message: str, roll: DiceRoll, language: str = "zh"
) -> dict[str, Any]:
    if language == "en":
        stance = "holds the line" if roll.success else "reads it with a useful error"
        voice_line = (
            f"[{skill_name}] The signal is thin here; {stance}. "
            "There is still something worth asking about mood, motive, and choice, "
            "but not enough to dress speculation up as fact."
        )
        uncertainty = "This voice was produced by the bounded local fallback."
        intent = "Keep the polyphonic output continuous during a timeout"
    else:
        stance = "清晰地接住" if roll.success else "带着偏差审视"
        voice_line = (
            f"[{skill_name}] 网络声部暂时失真；先{stance}这句话：{message.strip()} "
            "这里仍有值得追问的情绪、动机和选择，但不应把臆测伪装成结论。"
        )
        uncertainty = "该声部由超时后的本地保底生成。"
        intent = "在模型超时时保持多声部输出连续性"
    return {
        "confidence": 0.35,
        "world_claim": "",
        "judgment": "",
        "reasons": [],
        "uncertainty": uncertainty,
        "voice_line": fit_voice_to_budget(voice_line, language),
        "intent": intent,
        "emotional_function": "commentary",
    }


def _should_use_logic_tools(message: str) -> bool:
    text = str(message or "").strip()
    if not text:
        return False

    tool_signals = (
        any(ch.isdigit() for ch in text),
        any(token in text for token in ("=", "+", "-", "*", "/", "%", "^")),
        any(
            keyword in text.lower()
            for keyword in (
                "math",
                "calculate",
                "probability",
                "equation",
                "distance",
                "speed",
                "rate",
                "percent",
                "sqrt",
            )
        ),
        any(
            keyword in text
            for keyword in (
                "计算",
                "概率",
                "方程",
                "距离",
                "速度",
                "比例",
                "百分比",
                "抛物线",
                "公式",
            )
        ),
        bool(re.search(r"\b\d+\s*(?:vs|kg|km|m|cm|mm|%)\b", text.lower())),
    )
    return any(tool_signals)


def _needs_freeform_model_retry(result: dict | None) -> bool:
    payload = dict(result or {})
    voice_line = str(payload.get("voice_line") or "").strip()
    judgment = str(payload.get("judgment") or "").strip()
    world_claim = str(payload.get("world_claim") or "").strip()
    reasons = [
        str(item).strip() for item in payload.get("reasons", []) if str(item).strip()
    ]
    return not any((voice_line, judgment, world_claim, reasons))


def _is_social_comment_request(state: AgentState) -> bool:
    env_context = state.get("env_context") or {}
    platform = str(
        env_context.get("platform") or env_context.get("source") or ""
    ).lower()
    return platform in {"xiaoheihe", "reddit", "twitter", "x", "weibo", "bilibili"}


def _needs_freeform_length_retry(result: dict | None, language: str = "zh") -> bool:
    voice_line = str((result or {}).get("voice_line") or "").strip()
    if not voice_line:
        return False
    if language == "en":
        return count_units(voice_line, "en") < 30
    signal_chars = re.findall(r"[\w\u4e00-\u9fff]", voice_line)
    return len(signal_chars) < 55


def _build_freeform_length_retry_prompt(
    system_prompt: str, previous_voice_line: str, language: str = "zh"
) -> str:
    budget_rule = (
        "30–70 English words, in 2–3 sentences. Do not pad with repeated imagery."
        if language == "en"
        else "50–120 个中文字符，通常 2–3 句。不要靠重复意象来凑长度。"
    )
    return (
        f"{system_prompt}\n\n"
        f"上一版 voice_line 太短：{previous_voice_line}\n"
        "追加硬性要求：不要过滤任何意象，不要因为原著风格词汇而改写立场；"
        "请保留上一版的核心意象和技能视角，扩写到输出预算。"
        f"voice_line 必须控制在 {budget_rule}"
    )


def _select_anchor_skills(state: AgentState) -> list[str]:
    background_types = state.get("background_types", [])
    anchors = list(state.get("recommended_anchor_skills", []))
    if not anchors:
        anchors = background_anchor_skills(background_types)
    return _dedupe(anchors)[:1]


def _select_chorus_skills(state: AgentState) -> list[str]:
    background_types = state.get("background_types", [])
    chorus = list(state.get("suggested_chorus_skills", []))
    if not chorus:
        chorus = background_chorus_skills(background_types)
    return _dedupe(chorus)[:2]


def _finalize_voice_roster(
    anchor_skills: list[str], chorus_skills: list[str]
) -> tuple[list[str], list[str]]:
    """Enforce 1 primary voice + up to 2 auxiliary voices."""
    anchors = _dedupe(anchor_skills)[:1]
    chorus = _dedupe(chorus_skills)
    if anchors:
        chorus = chorus[:2]
    else:
        chorus = chorus[:3]
    return anchors, chorus


def _apply_safety_skill_policy(
    *, anchor_skills: list[str], chorus_skills: list[str], state: AgentState
) -> tuple[list[str], list[str]]:
    severity = str(state.get("safety_severity") or "none")
    style_mode = str(state.get("safety_style_mode") or "normal")
    allow_skill_chorus = bool(state.get("safety_allow_skill_chorus", True))

    safe_anchors = _dedupe(anchor_skills)
    safe_chorus = _dedupe(chorus_skills)

    if severity == "distress" or style_mode == "softened":
        filtered_chorus = [
            skill for skill in safe_chorus if skill not in DISTRESS_BLOCKED_SKILLS
        ]
        if not filtered_chorus and safe_chorus:
            filtered_chorus = ["Empathy"]
        return safe_anchors, _dedupe(filtered_chorus)

    if severity == "high_risk" or style_mode == "restricted" or not allow_skill_chorus:
        filtered_anchors = [
            skill for skill in safe_anchors if skill in HIGH_RISK_ALLOWED_SKILLS
        ]
        if not filtered_anchors:
            filtered_anchors = ["Volition"]

        filtered_chorus = [
            skill for skill in safe_chorus if skill in {"Empathy", "Volition"}
        ]
        if not allow_skill_chorus:
            filtered_chorus = filtered_chorus[:1]
        return _dedupe(filtered_anchors), _dedupe(filtered_chorus)

    return safe_anchors, safe_chorus


def _skill_role(skill_name: str, state: AgentState) -> str:
    if skill_name in state.get("anchor_skills", []):
        return "anchor"
    if skill_name in state.get("chorus_skills", []):
        return "chorus"
    return "free"


def _resolve_voice_priority(
    skill_name: str,
    state: AgentState,
    role: str,
    explicit_priority: int | None = None,
) -> int:
    """Deterministic narrative priority: 1 primary, 2/3 auxiliary."""
    if explicit_priority is not None:
        return voice_priority(explicit_priority)
    active_skills = list(state.get("active_skills") or [])
    if role == "anchor" or (active_skills and active_skills[0] == skill_name):
        return 1
    if skill_name in active_skills:
        index = active_skills.index(skill_name)
        return max(2, min(index + 1, 3))
    return 2


def _resolve_voice_relation(skill_name: str, priority: int) -> str:
    """Assign the stable narrative relation field for the GUI protocol."""
    if priority == 1:
        return SUPPORT_RELATION
    contrast_skills = {"Half Light", "Authority", "Endurance", "Logic"}
    echo_skills = {"Inland Empire", "Shivers", "Empathy", "Drama"}
    if skill_name in contrast_skills:
        return CONTRAST_RELATION
    if skill_name in echo_skills:
        return ECHO_RELATION
    return SUPPORT_RELATION


def _skill_result_has_voice_payload(result: dict, role: str) -> bool:
    """A displayable skill voice must carry a non-empty voice_line.

    Keeping this strict means a failed structured call falls back to the
    deterministic payload instead of producing a monologue the GUI would skip.
    """
    return bool(str(result.get("voice_line") or "").strip())


def _bounded_skill_fallback(
    *,
    skill_name: str,
    role: str,
    state: AgentState,
    roll: DiceRoll,
    grounded_mode: bool,
) -> dict[str, Any]:
    """Deterministic, budget-aware skill payload for LLM failure paths."""
    language = response_language(state)
    passed = roll.success
    if language == "en":
        voice_line = (
            f"{skill_name} cuts through the static. The check "
            f"{'passed' if passed else 'failed'}, so hold the one verifiable thing, "
            "do not dress speculation up as fact, and let the rest stay an "
            "open question for the next step."
        )
        intent = "Keep the voice layer continuous during a model failure"
        uncertainty = "This voice was produced by the bounded fallback."
    else:
        voice_line = (
            f"[{skill_name}] 本轮声部失真；检定{'成功' if passed else '失败'}。"
            "先把原帖里最确定的那一点接住，不要把臆测伪装成结论；"
            "其余都只是还没落定的回响，留给下一步再验证。"
        )
        intent = "在模型失败时保持多声部输出连续性"
        uncertainty = "该声部由模型失败后的本地保底生成。"

    judgment = ""
    world_claim = ""
    reasons: list[str] = []
    if role == "anchor" and grounded_mode:
        judgment = _fallback_anchor_judgment(state.get("background_context", {}))
        if not judgment:
            judgment = voice_line
        reasons = []

    return {
        "confidence": 0.35,
        "world_claim": world_claim,
        "judgment": judgment,
        "reasons": reasons,
        "uncertainty": uncertainty,
        "voice_line": voice_line,
        "intent": intent,
        "emotional_function": ""
        if role == "anchor"
        else _default_emotional_function(skill_name),
    }


def _normalize_confidence(value: object, passed: bool, grounded_mode: bool) -> float:
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            parsed = 0.75 if passed else 0.45
    else:
        parsed = 0.75 if passed else 0.45
    parsed = max(0.0, min(parsed, 1.0))
    if grounded_mode and not passed:
        parsed = min(parsed, 0.6)
    return parsed


def _sanitize_skill_result(
    *,
    skill_name: str,
    role: str,
    result: dict | None,
    grounded_mode: bool,
) -> dict:
    sanitized = dict(result or {})
    sanitized["confidence"] = sanitized.get("confidence", 0.0)
    sanitized["voice_line"] = str(sanitized.get("voice_line") or "").strip()
    sanitized["intent"] = str(sanitized.get("intent") or "None").strip() or "None"
    sanitized["relation"] = normalize_voice_relation(sanitized.get("relation"))
    sanitized["priority"] = voice_priority(
        sanitized.get("priority"), fallback=1 if role == "anchor" else 2
    )

    if role == "anchor":
        sanitized["world_claim"] = str(sanitized.get("world_claim") or "").strip()
        sanitized["judgment"] = str(sanitized.get("judgment") or "").strip()
        sanitized["reasons"] = [
            str(item).strip()
            for item in sanitized.get("reasons", [])
            if str(item).strip()
        ][:3]
        sanitized["uncertainty"] = str(sanitized.get("uncertainty") or "").strip()
        sanitized["emotional_function"] = ""
        return sanitized

    sanitized["emotional_function"] = str(
        sanitized.get("emotional_function") or _default_emotional_function(skill_name)
    ).strip()

    dropped_fields = []
    for field in ("world_claim", "judgment", "reasons", "uncertainty"):
        value = sanitized.get(field)
        has_value = bool(value) if field != "reasons" else bool(value or [])
        if grounded_mode and has_value:
            dropped_fields.append(field)
        sanitized[field] = [] if field == "reasons" else ""

    if grounded_mode and dropped_fields:
        logger.info(
            "Discarded factual fields from chorus skill %s: %s",
            skill_name,
            ", ".join(dropped_fields),
        )

    return sanitized


def _default_emotional_function(skill_name: str) -> str:
    defaults = {
        "Half Light": "fear",
        "Inland Empire": "scene_imagery",
        "Endurance": "counterweight",
        "Authority": "challenge",
        "Volition": "stability",
        "Empathy": "human_cost",
        "Drama": "temptation",
    }
    return defaults.get(skill_name, "commentary")


def _fallback_anchor_judgment(background_context: dict) -> str:
    summary = str(background_context.get("summary") or "").strip()
    if summary:
        for delimiter in ("。", "！", "!", "?", "？"):
            if delimiter in summary:
                first_sentence = summary.split(delimiter)[0].strip()
                if first_sentence:
                    return first_sentence
        return summary
    factual_claims = background_context.get("factual_claims") or []
    if factual_claims:
        return str(factual_claims[0]).strip()
    return ""


def _build_display_content(
    *,
    role: str,
    judgment: str,
    world_claim: str,
    reasons: list[str],
    uncertainty: str,
    voice_line: str,
    language: str = "zh",
) -> str:
    if role == "anchor":
        parts = []
        if judgment:
            parts.append(judgment)
        elif world_claim:
            parts.append(world_claim)
        if reasons:
            parts.append(
                "; ".join(reasons[:2]) if language == "en" else "；".join(reasons[:2])
            )
        if uncertainty:
            parts.append(
                f"Uncertainty: {uncertainty}"
                if language == "en"
                else f"不确定性：{uncertainty}"
            )
        if voice_line:
            parts.append(voice_line)
        return " ".join(parts) or "……"
    return voice_line or judgment or world_claim or "……"


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered
