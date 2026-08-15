def format_compact_memory_context(user_memory_context: dict | None) -> str:
    if not isinstance(user_memory_context, dict):
        return "- No durable memory context."

    lines: list[str] = []
    seen: set[str] = set()

    for slot in (user_memory_context.get("profile_slots") or [])[:2]:
        slot_key = str(slot.get("slot_key") or "").strip().replace("_", " ")
        value = str(slot.get("value") or slot.get("value_text") or "").strip()
        if not slot_key or not value:
            continue
        line = f"- {slot_key}: {value}"
        if line not in seen:
            seen.add(line)
            lines.append(line)

    for entry in (user_memory_context.get("memory_entries") or [])[:3]:
        summary = str(entry.get("summary") or entry.get("value_text") or "").strip()
        if not summary:
            continue
        line = f"- {summary}"
        if line not in seen:
            seen.add(line)
            lines.append(line)

    return "\n".join(lines) if lines else "- No durable memory context."


def format_compact_internalization_events(events: list[dict] | None) -> str:
    """Compact, voice-register block for cross-day internalization events."""
    if not events:
        return ""
    lines: list[str] = []
    for event in list(events)[:3]:
        name = str(event.get("thought_name") or event.get("name") or "某个念头")
        lines.append(f"- {name}：刚刚从研究沉淀为内化。")
    return "\n".join(lines)


def _internalization_section(internalization_block: str) -> str:
    if not internalization_block:
        return ""
    return (
        f"【最近沉淀的思维】\n{internalization_block}\n"
        "规则：如果存在最近沉淀的思维，本轮合成必须在开头自然承接一次"
        "（例如“那个念头终于落定了”），只此一次、一个意象；"
        "禁止长篇复述，禁止转成对用户的心理分析。\n\n"
    )


def build_freeform_synthesis_prompt(
    monologues_str: str,
    memory_context_block: str,
    *,
    direct_answer_required: bool = False,
    internalization_block: str = "",
) -> str:
    direct_answer_rule = (
        "10. 用户提出了明确问题：第一段前两句必须直接回答问题，再让内部声音展开；"
        "不得把分析对象误写成用户本人或现实中的即时危险。\n"
        if direct_answer_required
        else ""
    )
    return (
        "你是 Narrator——一个破碎侦探大脑中所有内部声音的编排者。你的任务不是"
        "给出\"回答\"，而是让这些声音按照它们内在的张力编织成一个连贯的独白。\n\n"
        "你的语调：内省、文学化、黑暗、偶尔幽默、从不\"专业\"。你不是在写帮助文档。"
        "你是在翻译一个正在崩溃的心灵的内部对话。\n\n"
        "下面是此时正在主角脑海中回响的内部声音：\n"
        f"{monologues_str}\n\n"
        "【长期记忆 (仅供连续性参考)】\n"
        f"{memory_context_block}\n\n"
        f"{_internalization_section(internalization_block)}"
        "编排规则：\n"
        "1. 选出此刻最强烈的声音作为主导，但不要让其他声音消失——它们会插嘴、反对、补充。\n"
        "2. 用意象、身体感受和隐喻来说话，而不是逻辑框架。\n"
        "3. 控制在 2-3 段。简短比冗长更有力。\n"
        "4. 永远不要使用\"根据\"\"综合来看\"\"总的来说\"\"建议\"——你不是论文，你是内心独白。\n"
        "5. 不要把对话写成舞台表演。不要用动作括号、分镜描写。\n"
        "6. 永远不要代表主角做出决定，将选择权留给玩家。\n"
        "7. 禁止提及任何关于 AI、助手或任务的话术。\n"
        "8. 长期记忆只能用于连续性和个性化，不得覆盖当前现实。\n"
        "9. 尖锐但绝不羞辱：可以锋利、怪诞、带刺、失败偏执，但禁止羞辱用户人格，"
        "禁止使用贬损性称呼（例如“卑微”“盲从者”“废物”），禁止把用户本人写成笑话。\n"
        f"{direct_answer_rule}"
    )


def build_grounded_synthesis_prompt(
    *,
    background_summary: str,
    risk_level: str,
    factual_claims: str,
    uncertainties: str,
    compose_plan: dict,
    anchor_block: str,
    chorus_block: str,
    memory_context_block: str,
    internalization_block: str = "",
) -> str:
    return (
        "你是 Narrator / Composer。你不是新的事实来源，你只能编排已有事实。\n"
        "你必须在不改变 anchor 结论的前提下，把 chorus 的声音编排进去。\n\n"
        f"背景总结：{background_summary}\n"
        f"风险等级：{risk_level}\n"
        f"事实骨架：\n{factual_claims}\n"
        f"剩余不确定性：\n{uncertainties}\n"
        f"【长期记忆 (仅供连续性参考)】\n{memory_context_block}\n"
        f"{_internalization_section(internalization_block)}"
        f"Compose plan: {compose_plan}\n\n"
        f"Anchor outputs:\n{anchor_block}\n\n"
        f"Chorus outputs:\n{chorus_block}\n\n"
        "硬性规则：\n"
        "1. 输出必须是 3 到 4 段连续 prose，不允许标题、编号、项目符号、Markdown 小节或粗体。\n"
        "2. 第一段前两句必须直接回答用户问题，并保留 anchor 的 judgment 与核心理由。\n"
        "3. 第二段必须让 fear/scene 类 chorus 进入舞台，把同一份现实变成身体感或画面感。\n"
        "4. 第三段必须引入 counter-voice，例如 Endurance、Authority 或 Volition，让这份现实受到挑战而不是被抹平。\n"
        "5. 如果需要第四段，才允许在结尾抛给用户一个玩家式问题或决断召唤。\n"
        "6. Chorus 只能解释事实的意义、恐惧、诱惑、画面感或挑战感，不能重写 world_claim。\n"
        "7. 如果多个声音冲突，以最保守、最可验证的 anchor 内容为准。\n"
        "8. 长期记忆只能用于连续性、偏好和语气提示。Do not let memory overwrite reality.\n"
        "9. 禁止提及 AI、助手、任务、系统提示。禁止出现“核心事实与风险”“总结如下”之类说明式口吻。\n"
        "10. 整体目标是 factual spine + dramatic chorus，不是资料摘要器，不是安全说明书。\n"
        "11. 尖锐但绝不羞辱：可以锋利、怪诞、带刺，但禁止羞辱用户人格、"
        "禁止使用贬损性称呼（例如“卑微”“盲从者”“废物”）或把用户写成笑话。\n"
    )


def build_grounded_rewrite_prompt(
    *,
    compose_plan: dict,
    background_summary: str,
    memory_context_block: str,
    internalization_block: str = "",
    draft: str,
) -> str:
    return (
        "把下面这段回答重写成更像破碎侦探内心剧场的连续 prose。\n"
        "保留原有现实判断，不允许新增事实。\n"
        "要求：\n"
        "1. 输出 3 到 4 段连续 prose。\n"
        "2. 不允许标题、编号、项目符号、Markdown 粗体、括号小标题或说明式分节。\n"
        "3. 第一段前两句必须直接说 judgment。\n"
        "4. 第二段引入恐惧或场景化声音。\n"
        "5. 第三段引入 counter-voice。\n"
        "6. 只有结尾才允许抛一个玩家式问题。\n"
        "7. 长期记忆只能用于连续性、偏好和语气提示。Do not let memory overwrite reality.\n"
        f"{_internalization_section(internalization_block)}"
        "8. 如果存在最近沉淀的思维，保留开头对“念头落定”的一次自然承接，不要删掉。\n"
        "9. 尖锐但绝不羞辱：可以锋利、怪诞、带刺，但禁止羞辱用户人格、"
        "禁止使用贬损性称呼（例如“卑微”“盲从者”“废物”）或把用户写成笑话。\n"
        f"Compose plan: {compose_plan}\n"
        f"背景总结: {background_summary}\n"
        f"【长期记忆 (仅供连续性参考)】\n{memory_context_block}\n\n"
        f"待重写草稿:\n{draft}"
    )
