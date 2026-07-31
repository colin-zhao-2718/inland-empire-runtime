import logging

from pydantic import BaseModel, Field

from inland_empire.core.state import AgentState
from inland_empire.llm.client import aextract_structured
from inland_empire.prompts.intent_resonance import build_intent_resonance_prompt

logger = logging.getLogger("InlandEmpire.Nodes.IntentResonance")


class ResonanceResult(BaseModel):
    skill_name: str = Field(description="匹配到的技能名，如果无匹配则填入 'None'")


async def intent_resonance_node(state: AgentState) -> dict:
    if state.get("needs_background") or state.get("response_mode") == "grounded":
        logger.info("Grounded or background-first mode active, skipping intent resonance.")
        return {"resonated_skill": None, "forced_volition": False}

    last_intents = state.get("last_turn_intents", [])
    if not last_intents:
        return {"resonated_skill": None, "forced_volition": False}

    intents_str = "\n".join(
        [f"- {item['skill']}: {item['intent']}" for item in last_intents]
    )
    prompt = build_intent_resonance_prompt(intents_str, state["message"])

    result = await aextract_structured(prompt, "", schema=ResonanceResult)

    if isinstance(result, dict):
        matched = result.get("skill_name")
        if matched and str(matched).lower() != "none":
            if any(item["skill"] == matched for item in last_intents):
                logger.info("Resonance matched skill: %s", matched)
                return {"resonated_skill": matched, "forced_volition": False}

    logger.info("No resonance match. Volition fallback enabled.")
    return {"resonated_skill": None, "forced_volition": True}
