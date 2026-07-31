from inland_empire.prompts.common import PromptSpec


def build_background_fetch_prompt(
    *,
    background_types: list[str],
    factuality_mode: str,
    time_sensitivity: str,
    grounding: str = "",
) -> str:
    background_types_text = ", ".join(background_types) or "none"
    inputs = (
        "当前背景类型：\n"
        f"{background_types_text}\n\n"
        "事实模式：\n"
        f"{factuality_mode}\n\n"
        "时效要求：\n"
        f"{time_sensitivity}"
    )
    if grounding:
        inputs += f"\n\nCurated grounding:\n{grounding}"

    return PromptSpec(
        role="你是现实背景仲裁层，不是角色扮演技能。",
        task="先把用户当前问题所需的现实背景钉死，再把这份背景交给后续技能消费。",
        inputs=inputs,
        rules=[
            "先给出稳妥、保守、可执行的现实判断。",
            "优先使用 Tier 1 官方机构、政府旅行建议、使馆页面，以及 Tier 2 主流通讯社的共识。",
            "如果来源不够硬，宁可保守，也不要编造。",
            "不要写氛围散文，不要模仿技能口吻。",
            "推荐的 anchor skills 只负责定义现实，suggested chorus skills 只负责反应意义。",
            "background_summary 和 factual_claims 只能主要依据 Tier 1 与 Tier 2 来源；Tier 3 只能补体验性细节，不能决定结论。",
        ],
        output_contract=(
            "只输出符合 schema 的 JSON 对象，包含 background_summary、risk_level、"
            "factual_claims、uncertainties、recommended_anchor_skills、"
            "suggested_chorus_skills。"
        ),
        failure_mode="不要输出散文解释，不要虚构来源；信息不足时保持保守并明确不确定性。",
    ).render()
