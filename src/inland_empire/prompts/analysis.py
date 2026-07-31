from inland_empire.prompts.common import PromptSpec

ANALYZE_RESPONSE_MODE_PROMPT = PromptSpec(
    role="你是聊天入口的响应模式分类器。",
    task=(
        "不要回答用户问题，只判断这条用户消息应该走"
        "“现实锚定/事实优先”还是“叙事/情绪/风格优先”。"
    ),
    inputs=(
        "调用方会把用户消息作为单独输入传入。\n"
        "你只需要根据该消息判断 needs_background、background_types、"
        "time_sensitivity 和相关控制字段。"
    ),
    rules=[
        "如果问题具有明显现实世界事实需求、时效性、风险判断、旅行建议、天气、新闻、政策、市场、体育或其他高风险属性，needs_background=true。",
        "如果内容更像梦境、情绪表达、自我反思、文学化倾诉或创作性闲聊，needs_background=false。",
        "background_types 只能从这些值中选择：travel, risk, news, environment, weather, policy, law, market, sports, history, geography。",
        "question_signals 只能从这些值中选择：time_sensitive, travel_safety, news, weather, policy, market, sports, high_stakes。",
        "time_sensitivity 只能返回 high 或 low。",
        "如果 needs_background=true，通常 response_mode=grounded，direct_answer_required=true，disable_lore_context=true。",
        "如果 needs_background=false，通常 response_mode=dramatic，direct_answer_required=false，disable_lore_context=false。",
        "保守判断。拿不准时，只有在明显涉及现实事实或风险时才开启 grounded。",
    ],
    output_contract=(
        "只输出符合 schema 的 JSON 对象，包含 needs_background、background_types、"
        "time_sensitivity、question_signals、direct_answer_required、"
        "disable_lore_context、response_mode。"
    ),
    failure_mode="不要解释，不要加前后缀，不要输出 schema 之外的文本。",
).render()
