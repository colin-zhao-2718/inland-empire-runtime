# --- Skill Name & Category Mapping ---
SKILL_INFO = {
    "logic": ("逻辑思维", "intellect"),
    "encyclopedia": ("博学多闻", "intellect"),
    "rhetoric": ("能说会道", "intellect"),
    "drama": ("故弄玄虚", "intellect"),
    "conceptualization": ("标新立异", "intellect"),
    "visual_calculus": ("见微知著", "intellect"),
    "volition": ("平心定气", "psyche"),
    "inland_empire": ("内陆帝国", "psyche"),
    "empathy": ("通情达理", "psyche"),
    "authority": ("争强好胜", "psyche"),
    "esprit_de_corps": ("同舟共济", "psyche"),
    "suggestion": ("循循善诱", "psyche"),
    "endurance": ("钢筋铁骨", "physique"),
    "pain_threshold": ("坚忍不拔", "physique"),
    "half_light": ("疑神疑鬼", "physique"),
    "physical_instrument": ("强身健体", "physique"),
    "electrochemistry": ("食髓知味", "physique"),
    "shivers": ("天人感应", "physique"),
    "perception": ("五感发达", "motorics"),
    "reaction_speed": ("反应速度", "motorics"),
    "hand_eye_coordination": ("眼明手巧", "motorics"),
    "interfacing": ("能工巧匠", "motorics"),
    "composure": ("从容自若", "motorics"),
    "savoir_faire": ("鬼祟玲珑", "motorics"),
    "intellect": ("智力", "intellect"),
    "psyche": ("精神", "psyche"),
    "physique": ("体格", "physique"),
    "motorics": ("身手", "motorics"),
}


def skill_info_key(skill_name: str) -> str:
    return (
        str(skill_name or "")
        .strip()
        .lower()
        .replace("/", "_")
        .replace(" ", "_")
    )


def skill_display_name(skill_name: str) -> str:
    key = skill_info_key(skill_name)
    display_name, _category = SKILL_INFO.get(key, (str(skill_name or ""), "unknown"))
    return display_name


def format_modifiers_structured(mods: dict) -> list:
    """将键值对转换为包含类别信息的结构化列表，拆分名字和数值"""
    if not mods:
        return []
    results = []
    for key, val in mods.items():
        is_cap = key.endswith("_learning_cap")
        base_key = key.replace("_learning_cap", "").lower()
        display_name, category = SKILL_INFO.get(base_key, (base_key, "unknown"))

        if is_cap:
            value_text = f" 学习上限提升至 {val}"
        else:
            sign = "+" if val > 0 else ""
            value_text = f" {sign}{val}"

        results.append(
            {"name": display_name, "value": value_text, "category": category.lower()}
        )
    return results
