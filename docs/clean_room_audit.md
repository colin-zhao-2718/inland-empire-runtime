# Clean-room audit (docs/product_direction.md §8, engine work §7.7)

Status: **audit complete, v1 original voice pack shipped, professional legal
confirmation still required before wider public promotion.**

## 1. What was audited

| Area | Inventory | Verdict |
|---|---|---|
| Dialogue corpus | data/source_data/skill_dialogues.json (~13 MB) — game dialogue © ZA/UM | **Copyrighted.** Now optional: scripts/export_original_corpus.py moves it to data/original/ (untracked); runtime degrades gracefully when absent. |
| 24 skill names & character designs | Logic … Composure (skill identifiers and Chinese display names) | **Game-derived identifiers.** The *text* of each voice is now original (pack below), but the names/archetype system originates from Disco Elysium. Renaming to a fully original skill taxonomy is a v2 clean-room decision; it is tracked here, not silently deferred. |
| Skill system prompts | src/inland_empire/prompts/skills.py | **Rewritten.** System prompts now load from the original voice pack; removed game-specific proper nouns (瑞瓦肖, 马丁内斯, 简卡普, 迪德里达达, 41分局, etc.). The remaining runtime prompt builders (cognition, narrative, onboarding, thoughts, image/lore client) were also swept of 极乐迪斯科/Disco Elysium references. |
| Skill lore descriptions | src/inland_empire/persona/skills_library.py lore_description | **Rewritten.** Previous values were translations of official ZA/UM skill descriptions; now sourced from the original pack. |
| Original voice pack | src/inland_empire/lore/data/original_voice_pack.json (packaged in the wheel via importlib.resources) | **New, original.** 24 skills × (archetype, original lore description, original system prompt, 2 original sample voice lines). No game proper nouns; Disco-inspired register only. |
| Thought names / problem / resolution | data/source_data/game_thought_definitions.json (game-seeded thought content) | **Partially derivative.** Thought *names* and narrative text are game-flavored; the mechanic content (triggers, modifiers) is functional. A v2 clean-room pass should re-author thought narrative text. Runtime truth remains SQLite-local; nothing here is required for the core loop. |
| Project name & visual identity | "Inland Empire", README/logo wording | **Name is the game's literal skill name.** Keep only with legal confirmation; v2 should consider a distinct working name. |
| Demo persona content | src/inland_empire/demo/ | **Original** (authored for this repo); no embedded game material. |
| Thought images | data/source_data/images (~106 MB) | **Likely game assets.** Moved by the same export script into data/original/; the runtime falls back to text-only rendering when absent. |

## 2. Clean-room test

With skill_dialogues.json and data/source_data/images removed:

- ie demo still runs fully offline (original voice pack + stub nodes).
- Freeform skill generation continues without lore RAG: LoreStore query returns
  nothing and prompts proceed with the original pack text.
- scripts/bootstrap_data.py skips the missing corpus with a warning (existing
  behavior), so a fresh clone never requires the third-party files.
- ie observe with a real LLM still produces polyphonic responses using the
  original pack prompts (verified live).

## 3. What remains before wide public promotion

1. **Professional legal confirmation** of the copyright boundary (explicitly
   required by §8; external, cannot be done inside this repo).
2. **v2 clean-room decisions** (tracked, not silently deferred):
   - rename the 24-skill taxonomy and Chinese display names;
   - re-author game-flavored thought names/problem/resolution text;
   - choose a distinct project/working name if legal review requires it.
3. Decide whether to keep the original corpus import path (data/original/)
   documented for users who already own the game (fair-use/import-by-user
   pattern), subject to the same legal review.
