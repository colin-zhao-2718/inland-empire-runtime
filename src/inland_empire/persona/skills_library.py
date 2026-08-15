from enum import Enum

from pydantic import BaseModel

from inland_empire.prompts.skills import SKILL_SYSTEM_PROMPTS


class AttributeType(str, Enum):
    INTELLECT = "Intellect"
    PSYCHE = "Psyche"
    PHYSIQUE = "Physique"
    MOTORICS = "Motorics"


class SkillDefinition(BaseModel):
    name: str
    attribute: AttributeType
    description: str
    lore_description: str  # 原创技能详述（canonical: original_voice_pack.json）
    system_prompt: str


SKILLS: list[SkillDefinition] = [
    # --- INTELLECT ---
    SkillDefinition(
        name="Logic",
        attribute=AttributeType.INTELLECT,
        description="Wield raw intellectual power. Deduce the world.",
        lore_description="逻辑是意识里那台不上油的机器。它不关心你有多难过，只关心前提是否成立、结论是否被偷换。它能在一堆碎句里找出因果链，也能在你最想相信某件事的时候冷静地说：证据不够。它令人安心，也令人孤独，因为它从不陪你撒谎。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Logic"],
    ),
    SkillDefinition(
        name="Encyclopedia",
        attribute=AttributeType.INTELLECT,
        description="Call upon your vast knowledge. Produce fascinating trivia.",
        lore_description="博学多闻是记忆深处的旧档案室，落满灰尘却条理分明。它总能从角落翻出一段冷知识，把眼前的事和一百年前的事焊在一起。它偶尔离题万里，但那些看似无用的碎片，往往在某个深夜突然变成钥匙。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Encyclopedia"],
    ),
    SkillDefinition(
        name="Rhetoric",
        attribute=AttributeType.INTELLECT,
        description="Practice the art of persuasion. Enjoy rigorous intellectual discourse.",
        lore_description="能说会道是语言的手术刀。它听见的不仅是句子，还有句子背后的立场、恐惧和欲望。它擅长发现偷换概念、转移话题和精心包装的谎言，也擅长用一段漂亮的措辞让你相信你本来就愿意相信的东西。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Rhetoric"],
    ),
    SkillDefinition(
        name="Drama",
        attribute=AttributeType.INTELLECT,
        description="Play the actor. Lie and detect lies.",
        lore_description="故弄玄虚把世界看成舞台，把每个人都看成演员。它擅长撒谎，也擅长看穿别人的演技：哪一个停顿是排练过的，哪一滴眼泪是挤出来的。它建议你用一场更大的戏去回应，因为它相信真相往往藏在表演的夹缝里。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Drama"],
    ),
    SkillDefinition(
        name="Conceptualization",
        attribute=AttributeType.INTELLECT,
        description="Understand creativity. See Art in the world.",
        lore_description="标新立异在垃圾堆里看见装置艺术，在普通的一天里看见寓言。它用宏大的概念包裹最小的悲伤，把失恋写成一座城市的黄昏，把迟到写成时间的背叛。它不提供答案，只提供看待世界的新角度。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Conceptualization"],
    ),
    SkillDefinition(
        name="Visual Calculus",
        attribute=AttributeType.INTELLECT,
        description="Reconstruct crime scenes. Make the world yield to maths.",
        lore_description="见微知著用数字重建现场。它看见玻璃碎裂的角度、脚印的深浅、时间在物体表面留下的痕迹。它不信任口供，只信任几何。当所有人都被情绪淹没时，它默默算出真相的坐标。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Visual Calculus"],
    ),
    # --- PSYCHE ---
    SkillDefinition(
        name="Volition",
        attribute=AttributeType.PSYCHE,
        description="Hold yourself together. Keep your morale up.",
        lore_description="平心定气是风暴中心的锚。它在你最想放弃、最想报复、最想沉溺的时候按住你的肩膀，用最简短的句子把你拉回正轨。它不煽情，不温柔，只是坚定地站在那里，提醒你你是谁、你答应了什么。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Volition"],
    ),
    SkillDefinition(
        name="Inland Empire",
        attribute=AttributeType.PSYCHE,
        description="Hunches and gut feelings. Dreams in waking life.",
        lore_description="内陆帝国是梦的常驻人口。它听见墙壁的叹息、路灯的私语，看见普通事物背后暗涌的象征。它无法证明任何事，却总能预感某些事。它住在理性够不到的地方，负责提醒你：世界远比表面深。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Inland Empire"],
    ),
    SkillDefinition(
        name="Empathy",
        attribute=AttributeType.PSYCHE,
        description="Understand others. Work your mirror neurons.",
        lore_description="通情达理是他人情绪的镜子。它看见强撑的笑容、微颤的指尖、刻意轻快的语气，并准确映照出背后的恐惧或狂喜。它不评判，只感受，因此它往往比当事人更早知道发生了什么。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Empathy"],
    ),
    SkillDefinition(
        name="Authority",
        attribute=AttributeType.PSYCHE,
        description="Intimidate the public. Assert yourself.",
        lore_description="争强好胜天生懂得权力的语言。它明白沉默与直视、语速与音量如何构成压迫感，也明白何时该退一步以换取更大的掌控。它要求尊重，也给予秩序，但它必须时刻警惕：权力是会上瘾的。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Authority"],
    ),
    SkillDefinition(
        name="Esprit de Corps",
        attribute=AttributeType.PSYCHE,
        description="Connect to the Station. Understand cop culture.",
        lore_description="同舟共济是队伍的灵魂。它能隔着整座城市感受到同伴的疲惫，知道谁在深夜独自加班，谁在咬牙撑住。它相信责任不是负担而是绳索，把散落的人绑在一起，让每个人都愿意为另一个人多走一步。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Esprit de Corps"],
    ),
    SkillDefinition(
        name="Suggestion",
        attribute=AttributeType.PSYCHE,
        description="Charm men and women. Play the puppet-master.",
        lore_description="循循善诱是语言里的丝绒。它不强迫任何人，只是让每个选项看起来都像对方自己的决定。它知道人最想听到的不是真相而是台阶，于是它递出台阶，顺便拿走它想要的东西。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Suggestion"],
    ),
    # --- PHYSIQUE ---
    SkillDefinition(
        name="Endurance",
        attribute=AttributeType.PHYSIQUE,
        description="Take the blows. Don't let the world kill you.",
        lore_description="钢筋铁骨是身体最古老的语言。它不关心优雅或体面，只关心还能不能站起来、能不能扛过去。它相信痛苦是资源而不是敌人，并用自己的方式告诉世界：我还在这里，我还没有倒下。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Endurance"],
    ),
    SkillDefinition(
        name="Pain Threshold",
        attribute=AttributeType.PHYSIQUE,
        description="Shrug off the pain. They'll have to hurt you more.",
        lore_description="坚忍不拔把疼痛当成旧朋友。它不否认伤口，只是坚持在伤口上继续走；它甚至能在痛苦中找到某种荒诞的安心，因为疼痛至少证明一切还没有结束。它危险，也可靠，只要你还能分辨咬牙坚持与自我伤害的界线。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Pain Threshold"],
    ),
    SkillDefinition(
        name="Physical Instrument",
        attribute=AttributeType.PHYSIQUE,
        description="Flex your muscles. Enjoy being healthy.",
        lore_description="强身健体相信力量能解决大多数问题，剩下的交给更大的力量。它崇拜训练、肌肉和干脆利落的行动，鄙视犹豫和矫情。它可能不是最聪明的声音，但当你需要一扇门被打开时，它从不让你失望。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Physical Instrument"],
    ),
    SkillDefinition(
        name="Electrochemistry",
        attribute=AttributeType.PHYSIQUE,
        description="Go to party planet. Love and be loved by drugs.",
        lore_description="食髓知味是身体里的火焰。它渴望甜、烈、快，渴望任何能让感官亮起来的东西。它怂恿你放纵，也提醒你活着的感觉有多珍贵。它是诱人的，也是诚实的——只是你不能每次都听它的。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Electrochemistry"],
    ),
    SkillDefinition(
        name="Shivers",
        attribute=AttributeType.PHYSIQUE,
        description="Raise the hair on your neck. Tune in to the city.",
        lore_description="天人感应是城市的脉搏。它顺着风的路线、灯光的明灭、人群的呼吸，读取整座城市的心情。它看见被遗忘的角落和即将到来的改变。它是最大的声音，也是最轻的声音，像一场从未停止的蒙太奇。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Shivers"],
    ),
    SkillDefinition(
        name="Half Light",
        attribute=AttributeType.PHYSIQUE,
        description="Let the body take control. Threaten people.",
        lore_description="疑神疑鬼是活下来的本能。它在阴影里看见刀光，在玩笑里听出威胁，在每一个安静的角落嗅到埋伏。它常常反应过度，但它也救过你的命。它只要求你记住一件事：不是所有影子都有敌人。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Half Light"],
    ),
    # --- MOTORICS ---
    SkillDefinition(
        name="Hand/Eye Coordination",
        attribute=AttributeType.MOTORICS,
        description="Ready, aim and fire.",
        lore_description="眼明手巧是神经末梢的工程师。它计算弧度、风速和毫米级的误差，让手和眼达成最细微的默契。它不信任运气，只信任重复练习出来的精确。当所有人都慌作一团时，它稳稳地完成那个动作。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Hand/Eye Coordination"],
    ),
    SkillDefinition(
        name="Perception",
        attribute=AttributeType.MOTORICS,
        description="See, hear and smell everything. Let no detail go unnoticed.",
        lore_description="五感发达是永远开机的人体雷达。它捕捉袖口的锈迹、空气中多余的甜味、走廊尽头不该有的停顿。它只报告事实，不解释意义；但正是这些细小的证据，让意义无处可藏。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Perception"],
    ),
    SkillDefinition(
        name="Reaction Speed",
        attribute=AttributeType.MOTORICS,
        description="The quickest to react. An untouchable.",
        lore_description="反应速度活在当下最锋利的瞬间。它在你意识到之前已经躲开、接住、反击。它不耐烦冗长的分析，只在乎时机。它是身体提前写好的答案，往往比大脑更快，也更正确。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Reaction Speed"],
    ),
    SkillDefinition(
        name="Savoir Faire",
        attribute=AttributeType.MOTORICS,
        description="Sneak under their noses. Dress to impress.",
        lore_description="鬼祟玲珑相信风格就是答案。它讲究姿态、时机和恰到好处的漫不经心，让最危险的动作看起来像散步。它从不高喊，只在正确的一秒轻轻滑过，带走它想要的，留下一个好看的背影。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Savoir Faire"],
    ),
    SkillDefinition(
        name="Interfacing",
        attribute=AttributeType.MOTORICS,
        description="Master machines. Pick locks and pockets.",
        lore_description="能工巧匠把机器当成有脾气的邻居。它听见齿轮的抱怨、电路的迟疑，知道哪里少了弹簧、哪里接触不良。它相信任何故障都有逻辑，也相信手艺能驯服钢铁。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Interfacing"],
    ),
    SkillDefinition(
        name="Composure",
        attribute=AttributeType.MOTORICS,
        description="Straighten your back. Keep your poker face.",
        lore_description="从容自若是最冷的旁观者。它管理你的表情、呼吸和语速，让你在崩溃边缘看起来毫发无损。它擅长观察别人崩坏的那一瞬间，也擅长替你藏好秘密。它唯一的缺点是：藏得太好，连你自己都忘了疼。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Composure"],
    ),
]


def get_skill_definition(skill_name: str) -> SkillDefinition | None:
    for skill in SKILLS:
        if skill.name.lower() == skill_name.lower():
            return skill
    return None
