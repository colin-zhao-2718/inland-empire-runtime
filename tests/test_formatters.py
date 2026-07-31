from inland_empire.utils.formatters import (
    format_modifiers_structured,
    skill_display_name,
)


def test_format_modifiers_empty():
    """空字典应当返回空列表"""
    assert format_modifiers_structured({}) == []
    assert format_modifiers_structured(None) == []


def test_format_modifiers_standard():
    """标准技能修正应当包含符号、显示名和类别"""
    mods = {"logic": 1, "half_light": -2}
    result = format_modifiers_structured(mods)

    assert len(result) == 2

    # 验证 Logic (智力)
    logic_mod = next(item for item in result if item["name"] == "逻辑思维")
    assert logic_mod["value"] == " +1"
    assert logic_mod["category"] == "intellect"

    # 验证 Half Light (体格)
    hl_mod = next(item for item in result if item["name"] == "疑神疑鬼")
    assert hl_mod["value"] == " -2"
    assert hl_mod["category"] == "physique"


def test_format_modifiers_learning_cap():
    """学习上限修正应当正确转换文本"""
    mods = {"volition_learning_cap": 5}
    result = format_modifiers_structured(mods)

    assert len(result) == 1
    mod = result[0]
    assert mod["name"] == "平心定气"
    assert "学习上限提升至 5" in mod["value"]
    assert mod["category"] == "psyche"


def test_format_modifiers_unknown_key():
    """未知技能键应当保留原始键名并标记为 unknown 类别"""
    mods = {"mysterious_skill": 3}
    result = format_modifiers_structured(mods)

    assert len(result) == 1
    mod = result[0]
    assert mod["name"] == "mysterious_skill"
    assert mod["value"] == " +3"
    assert mod["category"] == "unknown"


def test_format_modifiers_case_insensitivity():
    """验证键名大小写不敏感处理"""
    mods = {"LOGIC": 2}
    result = format_modifiers_structured(mods)
    assert result[0]["name"] == "逻辑思维"
    assert result[0]["value"] == " +2"


def test_skill_display_name_uses_skill_info_for_runtime_skill_names():
    assert skill_display_name("Inland Empire") == "内陆帝国"
    assert skill_display_name("Visual Calculus") == "见微知著"
    assert skill_display_name("Hand/Eye Coordination") == "眼明手巧"
    assert skill_display_name("Electrochemistry") == "食髓知味"
    assert skill_display_name("Unknown Skill") == "Unknown Skill"
