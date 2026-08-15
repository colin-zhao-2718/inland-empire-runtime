"""Skill system prompts — canonical source is the original voice pack."""

from inland_empire.lore.original_voice_pack import ORIGINAL_VOICE_PACK

SKILL_SYSTEM_PROMPTS: dict[str, str] = {
    name: entry["system_prompt"]
    for name, entry in ORIGINAL_VOICE_PACK.items()
}
