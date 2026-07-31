from inland_empire.prompts.common import PromptSpec


def build_intent_resonance_prompt(intents_str: str, user_message: str) -> str:
    return PromptSpec(
        role="你是一个快速而保守的意图匹配器。",
        task="判断用户最新发言是否在回应上一轮某个特定技能声音的意图。",
        inputs=(
            "上一轮技能意图列表：\n"
            f"{intents_str}\n\n"
            "用户最新发言：\n"
            f"{user_message}"
        ),
        rules=[
            "只能从给定技能列表中选择一个 skill_name。",
            "如果用户发言没有明显回应任何一个意图，返回 None。",
            "不要创造列表中不存在的技能名。",
            "优先保守，不确定时返回 None。",
        ],
        output_contract='返回结构化结果：{"skill_name": "<技能名或None>"}',
        failure_mode="信息不足、语义模糊、多个候选接近时，一律返回 None。",
    ).render()
