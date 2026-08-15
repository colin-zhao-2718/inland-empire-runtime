from enum import Enum
from typing import Any, TypeAlias

from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field, SkipValidation

UserID: TypeAlias = str


class BaseAttributes(BaseModel):
    intellect: int = 3
    psyche: int = 3
    physique: int = 3
    motorics: int = 3

    def get(self, key: str, default: int | None = None) -> int | None:
        return getattr(self, key, default)


# --- 1. 技能状态节点 ---
class SkillState(BaseModel):
    base_level: int = 1  # 初始加点
    learning_cap: int = 6  # 动态上限

    def get_current_level(self, dynamic_modifier: int) -> int:
        """实时计算当前等级，确保不突破上限"""
        return min(self.base_level + dynamic_modifier, self.learning_cap)


# --- 2. 思维状态定义 ---
class ThoughtState(str, Enum):
    DISCOVERED = "discovered"  # 潜意识感应到，出现在列表但未开始计时
    RESEARCHING = "researching"  # 正在占用槽位研究
    INTERNALIZED = "internalized"  # 已化为本能
    FORGOTTEN = "forgotten"  # 已遗忘


class Thought(BaseModel):
    id: str
    user_thought_id: str | None = None
    thought_definition_id: str | None = None
    name: str
    english_name: str = ""
    state: ThoughtState = ThoughtState.RESEARCHING
    progress: int = 0
    required_progress: int = 10

    # 叙事内容
    problem: str = ""
    resolution: str = ""

    # 动态数值机制
    research_modifiers: dict[str, int] = Field(default_factory=dict)
    resolution_modifiers: dict[str, int] = Field(default_factory=dict)

    # 叙事干预：将无法代码化的逻辑转化为 LLM 指令
    narrative_override: str | None = None

    # 条件增益
    event_buffs: dict[str, dict[str, int]] = Field(default_factory=dict)

    # 检索与视觉
    trigger_semantics: str | list[str] = ""
    image_prompt: str = ""
    image_url: str | None = None
    source_type: str | None = None
    semantic_text_version: str | None = None
    definition_updated_at: str | None = None


class UserSkillStats(BaseModel):
    skill_name: str
    activated_count: int = 0
    resonated_count: int = 0
    last_activated_at: str | None = None
    last_resonated_at: str | None = None


def user_skill_stats_to_dict(stats: UserSkillStats) -> dict[str, Any]:
    """Canonical shape for skill_stats in snapshots (matches DB repo output)."""
    payload: dict[str, Any] = {
        "activated_count": stats.activated_count,
        "resonated_count": stats.resonated_count,
    }
    if stats.last_activated_at:
        payload["last_activated_at"] = stats.last_activated_at
    if stats.last_resonated_at:
        payload["last_resonated_at"] = stats.last_resonated_at
    return payload


class UserProfile(BaseModel):
    user_id: str
    base_attributes: BaseAttributes = Field(default_factory=BaseAttributes)
    skills: list[UserSkillStats] = Field(default_factory=list)
    thoughts: list[Thought] = Field(default_factory=list)
    has_onboarded: bool = False


# --- 3. 全局用户人格模型 (UserPsyche / UserGraphState) ---
class UserPsyche(BaseModel):
    user_id: str
    name: str = "Seeker"

    # 核心属性（基础值）
    # intellect, psyche, physique, motorics 为 4 大属性
    # 这里我们也可以将其映射为基础 Skills 的集合
    base_attributes: BaseAttributes = Field(default_factory=BaseAttributes)

    # 24 个细分技能的状态
    skills: dict[str, SkillState] = Field(default_factory=dict)

    # 技能使用统计（DB 持久化的真实值，供快照与成长弧线使用）
    skill_stats: dict[str, UserSkillStats] = Field(default_factory=dict)

    # 思维阁
    thoughts: list[Thought] = Field(default_factory=list)

    # 日志
    inference_log: list[str] = Field(default_factory=list)

    @property
    def current_modifiers(self) -> dict[str, int]:
        """动态计算当前生效的所有增减益"""
        total_mods = {}
        for t in self.thoughts:
            mods_to_apply = {}
            if t.state == ThoughtState.RESEARCHING:
                mods_to_apply = t.research_modifiers
            elif t.state == ThoughtState.INTERNALIZED:
                mods_to_apply = t.resolution_modifiers

            for stat, val in mods_to_apply.items():
                if "_learning_cap" in stat:
                    skill_name = stat.replace("_learning_cap", "")
                    if skill_name in self.skills:
                        self.skills[skill_name].learning_cap = max(
                            self.skills[skill_name].learning_cap, val
                        )
                else:
                    total_mods[stat] = total_mods.get(stat, 0) + val
        return total_mods

    @property
    def active_narrative_overrides(self) -> str:
        """提取所有生效的叙事指令，准备注入 Prompt"""
        overrides = [
            t.narrative_override
            for t in self.thoughts
            if t.state == ThoughtState.INTERNALIZED and t.narrative_override
        ]
        return "\n".join(overrides) if overrides else ""

    def get_skill_level(self, skill_name: str) -> int:
        """
        获取技能最终值。逻辑：
        1. 找到该技能所属的大类属性 (Intellect, Psyche, Physique, Motorics)。
        2. 基础分 = 该大类属性的基础分。
        3. 增益 = (大类属性增益) + (该技能特定增益)。
        4. 结果 = min(基础分 + 增益, 学习上限)。
        """
        # 建立技能到属性的映射 (简化版，仅列出常用的，实际应从 library 获取)
        skill_to_attr = {
            "Logic": "intellect",
            "Encyclopedia": "intellect",
            "Rhetoric": "intellect",
            "Drama": "intellect",
            "Conceptualization": "intellect",
            "Visual Calculus": "intellect",
            "Volition": "psyche",
            "Inland Empire": "psyche",
            "Empathy": "psyche",
            "Authority": "psyche",
            "Suggestion": "psyche",
            "Esprit de Corps": "psyche",
            "Endurance": "physique",
            "Pain Threshold": "physique",
            "Half Light": "physique",
            "Physical Instrument": "physique",
            "Electrochemistry": "physique",
            "Shivers": "physique",
            "Perception": "motorics",
            "Reaction Speed": "motorics",
            "Hand/Eye Coordination": "motorics",
            "Interfacing": "motorics",
            "Composure": "motorics",
            "Savvy": "motorics",
        }

        attr_key = skill_to_attr.get(skill_name, "intellect")
        base_val = self.base_attributes.get(attr_key, 3)

        # 获取所有增益
        mods = self.current_modifiers
        attr_mod = mods.get(attr_key, 0)
        skill_mod = mods.get(skill_name, 0)

        total_mod = attr_mod + skill_mod

        # 获取学习上限
        skill_state = self.skills.get(skill_name, SkillState(base_level=base_val))

        return min(base_val + total_mod, skill_state.learning_cap)


class UserSession(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: UserID
    user_psyche: UserPsyche
    agent_graph: SkipValidation[CompiledStateGraph]
