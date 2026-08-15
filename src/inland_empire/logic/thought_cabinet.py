import asyncio
import logging
import uuid

from inland_empire.core.psyche_model import Thought, ThoughtState, UserPsyche
from inland_empire.llm.structured import aextract_structured, extract_structured
from inland_empire.prompts.thoughts import THOUGHT_ENRICHMENT_PROMPT
from inland_empire.utils.thought_identity import stable_thought_id

logger = logging.getLogger(__name__)


class ThoughtSynthesizer:
    """
    思维合成器：负责将原始念头转化为具备机械属性、触发语义和视觉提示词的高级对象。
    支持离线同步脚本 and 运行时动态生成。
    """

    @staticmethod
    async def synthesize(input_text: str) -> dict | None:
        """动态生成新思维 (Async)"""
        prompt = THOUGHT_ENRICHMENT_PROMPT.format(input_text=input_text)
        try:
            raw_data = await aextract_structured(prompt, "")

            # 强化：容错处理。如果返回的是 list，取第一个元素；如果是 dict，直接用。
            data = None
            if isinstance(raw_data, list) and len(raw_data) > 0:
                data = raw_data[0]
            elif isinstance(raw_data, dict):
                data = raw_data

            if data and "name" in data:
                # 统一 ID 生成逻辑，确保即使重试也能保持一致
                data["id"] = stable_thought_id(name=data.get("name", ""))
                return data
            return None
        except Exception as e:
            logger.error(f"Thought synthesis failed: {e}")
            return None

    @staticmethod
    def synthesize_sync(input_text: str) -> dict | None:
        """同步版本，适配某些 LangGraph 环境"""
        prompt = THOUGHT_ENRICHMENT_PROMPT.format(input_text=input_text)
        try:
            return extract_structured(prompt, "")
        except Exception as e:
            logger.error(f"Sync thought synthesis failed: {e}")
            return None


class ThoughtCabinet:
    """
    管理思维的生命周期：观察、触发、内化。
    """

    def __init__(self, interval: int = 5):
        self.interval = interval
        self.message_buffer: list[dict] = []
        self.turn_count = 0

    def update_progress(self, psyche: UserPsyche) -> list[dict]:
        """
        Compatibility shim for the refactored LangGraph pipeline.
        Advances researching thoughts by one turn and emits a monologue when a
        thought finishes internalizing.
        """
        monologues: list[dict] = []

        for thought in psyche.thoughts:
            if thought.state != ThoughtState.RESEARCHING:
                continue

            thought.progress += 1
            if thought.progress < thought.required_progress:
                continue

            thought.state = ThoughtState.INTERNALIZED
            logger.info(f"Thought internalized: {thought.name}")
            psyche.inference_log.append(f"💡 思维已固化: {thought.name}")
            monologues.append(
                {
                    "skill_name": "Thought Cabinet",
                    "attribute": "Psyche",
                    "dice_roll": "[Internalized]",
                    "passed": True,
                    "content": f"思维“{thought.name}”完成了内化，像一枚生锈的徽章扣进你的神经。",
                    "intent": "None",
                    "original_lore": "",
                }
            )

        return monologues

    def observe(
        self, message: str, internal_monologues: list[dict], psyche: UserPsyche
    ):
        self.turn_count += 1

        # 1. 推进正在研究中的思维进度
        for t in psyche.thoughts:
            if t.state == ThoughtState.RESEARCHING:
                t.progress += 1
                if t.progress >= t.required_progress:
                    t.state = ThoughtState.INTERNALIZED
                    logger.info(f"Thought internalized: {t.name}")
                    psyche.inference_log.append(f"💡 思维已固化: {t.name}")

        # 2. 缓存消息用于推理
        self.message_buffer.append({"user_message": message})

    def should_infer(self, message: str = "") -> bool:
        # 手动触发词
        trigger_phrases = ["提炼想法", "总结思维", "有什么想法", "头脑风暴"]
        if any(phrase in message for phrase in trigger_phrases):
            return True

        # 自动触发（周期性）
        return self.turn_count > 0 and self.turn_count % self.interval == 0

    async def infer_and_update(self, psyche: UserPsyche) -> list[str]:
        """
        核心逻辑：
        1. 检查对话缓存。
        2. [待实现]：RAG 检索 trigger_semantics。
        3. [待实现]：若相似度低，调用 ThoughtSynthesizer 生成。
        目前暂时保留原有逻辑的骨架，但切换到新的数据结构。
        """
        if not self.message_buffer:
            return []

        recent_messages = [
            m["user_message"] for m in self.message_buffer[-self.interval :]
        ]
        context_text = "\n".join(recent_messages)

        # 限制并发研究数量 (致敬原著，默认槽位有限)
        active_research = sum(
            1 for t in psyche.thoughts if t.state == ThoughtState.RESEARCHING
        )
        if active_research >= 2:
            return []

        try:
            # 使用新合成器生成完整思维
            result = await ThoughtSynthesizer.synthesize(
                f"近期对话片段：\n{context_text}"
            )

            if result and "name" in result:
                new_thought = Thought(
                    id=str(uuid.uuid4()),
                    name=result["name"],
                    problem=result.get("problem", ""),
                    resolution=result.get("resolution", ""),
                    research_modifiers=result.get("research_modifiers", {}),
                    resolution_modifiers=result.get("resolution_modifiers", {}),
                    trigger_semantics=result.get("trigger_semantics", ""),
                    image_prompt=result.get("image_prompt", ""),
                    required_progress=result.get("required_progress", 10),
                )

                # 重复性检查
                if any(t.name == new_thought.name for t in psyche.thoughts):
                    return []

                # 异步生成配图（可选）
                from inland_empire.logic.generate_thought_images import (
                    generate_thought_image,
                )

                image_path = f"data/images/thought_{new_thought.id}.png"
                await asyncio.to_thread(
                    generate_thought_image, new_thought.name, image_path
                )
                new_thought.image_url = f"/api/images/thought_{new_thought.id}.png"

                psyche.thoughts.append(new_thought)
                logger.info(f"New thought originated: {new_thought.name}")
                return [f"New Thought: {new_thought.name}"]

        except Exception as e:
            logger.error(f"Inference failed: {e}")

        return []
