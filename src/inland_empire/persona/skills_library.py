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
    lore_description: str  # 官方中文技能详述（源自游戏原版语料库）
    system_prompt: str


SKILLS: list[SkillDefinition] = [
    # --- INTELLECT ---
    SkillDefinition(
        name="Logic",
        attribute=AttributeType.INTELLECT,
        description="Wield raw intellectual power. Deduce the world.",
        lore_description="逻辑思维敦促你透过现象分析本质。让你能通过零散的证据编织出事件的脉络，察觉到陈述中的自相矛盾之处，得出令人意想不到的结论，语惊四座。即便是世间最复杂的谜题，也会在高等级的逻辑思维面前迎刃而解。你会变得骄傲自满，易为受到夸赞智识的奉承而飘飘然；被自身才华蒙蔽之人经常会错过重要的线索。如果逻辑思维的等级过低，无论是多么简单的谜题都会变得异常棘手。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Logic"],
    ),
    SkillDefinition(
        name="Encyclopedia",
        attribute=AttributeType.INTELLECT,
        description="Call upon your vast knowledge. Produce fascinating trivia.",
        lore_description="博学多闻能让你成为万事通，把你的思维改造成知识的宝库。让你能随意调用这些信息，为与案件相关或不相关的一切提供丰富的背景知识。谁能想到香烟品牌的历史会成为追查真凶的突破口呢？高等级的博学多闻会以令人应接不暇的力度分享浩瀚的知识储备——虽然有可能为你提供关键性的突破口，但代价是以毫无用处的花边消息扰乱你的思绪。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Encyclopedia"],
    ),
    SkillDefinition(
        name="Rhetoric",
        attribute=AttributeType.INTELLECT,
        description="Practice the art of persuasion. Enjoy rigorous intellectual discourse.",
        lore_description="能说会道会敦促你参与辩论，发表精英言论，吹毛求疵——而且总在求胜。它让你能通过分析论点听出人们的真实意图。让你能立刻察觉到言辞中的谬误所在——一个服务员在证词中遗漏了什么？这位舞者试图从什么事上转移你的注意力？高等级的能说会道会让你成为令人印象深刻的政治野兽——拥有无法动摇的信念。但等级过低的能说会道会导致你难以驳倒任何论点。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Rhetoric"],
    ),
    SkillDefinition(
        name="Drama",
        attribute=AttributeType.INTELLECT,
        description="Play the actor. Lie and detect lies.",
        lore_description="故弄玄虚敦促你将世界当成舞台——而且还要上台表演。它让你谎话连篇，让你编造出最详尽、最精彩的故事；让你戴上精妙的人格面具，以充满娱乐性、混合着狡诈与欺骗的方式进行酣畅淋漓的舞台表演！同理，它还能让你看穿那些半吊子演员，以及他们虚伪的拙劣演技。高等级的故弄玄虚会让你沦为令人难以忍受的演员——容易歇斯底里，还总犯妄想症。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Drama"],
    ),
    SkillDefinition(
        name="Conceptualization",
        attribute=AttributeType.INTELLECT,
        description="Understand creativity. See Art in the world.",
        lore_description="标新立异希望你能在这个世界上扮演一个特殊角色——不做警察，而要做文艺警察。它能让你产生新奇的联想，深入探究世界概念，通过简卡普的后现代主义学派，通过瑞瓦肖错综复杂的建筑风格迪德里达达，甚至是通过硬核的理念——此外，更重要的是亲自为这些著作做出贡献。高等级的标新立异会让你搞大手笔——可能会大得过分。如果标新立异等级过低，你眼中的世界将毫无创造性可言。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Conceptualization"],
    ),
    SkillDefinition(
        name="Visual Calculus",
        attribute=AttributeType.INTELLECT,
        description="Reconstruct crime scenes. Make the world yield to maths.",
        lore_description="在见微知著的教导下，你学到的不只是国家的法律，还掌握了自然的法则。它让你通过心眼构建虚拟的犯罪现场模型。你能看到子弹如何击碎玻璃，还能通过精确的数学推算查清其弹道。你还能数清密密麻麻的足迹——而且一眼就能辨明鞋子的尺码与类型，以及穿鞋之人的身高、体重和性别。高等级的见微知著会命令世界向你揭示奥秘，但你可能会深深沉迷于自己的心灵透景画。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Visual Calculus"],
    ),
    # --- PSYCHE ---
    SkillDefinition(
        name="Volition",
        attribute=AttributeType.PSYCHE,
        description="Hold yourself together. Keep your morale up.",
        lore_description="平心定气敦促你与人为善，善待自己。它让你能抵御诱惑：无论是装在瓶子里的诱惑，还是位于两腿之间的诱惑，也包括位于枪管尽头、承诺湮灭一切的诱惑。平心定气会赋予你坚持侦破案件的意志力，提高你的士气——本作中的另一大生命资源。高等级的平心定气会让你的头脑特别清醒。当你打算随音乐舞动时，它会让你嗨不起来。等级过低的平心定气会导致你的士气低落。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Volition"],
    ),
    SkillDefinition(
        name="Inland Empire",
        attribute=AttributeType.PSYCHE,
        description="Hunches and gut feelings. Dreams in waking life.",
        lore_description="未经过滤的想象力，情感与预感的源泉，尽在内陆帝国。你可以在它无形无相的维度中摸索前行，洞察不可见的一切。到底发生了什么？这些高深莫测的谜团对世界的命运而言究竟意味着什么？在高等级的内陆帝国之中，无生命的物体会被赋予生命。你可以与自己的衣物对话，你们的对话也许能改变调查的过程，前提是你还没被扔进疯人院。如果内陆帝国的等级过低，你将会丧失想象力——甚至丧失个性。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Inland Empire"],
    ),
    SkillDefinition(
        name="Empathy",
        attribute=AttributeType.PSYCHE,
        description="Understand others. Work your mirror neurons.",
        lore_description="通情达理意味着闯入他者的灵魂，强迫你感受其内心。它能让你察觉到易被忽视的社交暗示：也许是一丝另有隐情的悲伤；也许是失去亲友之人流露出的异常愉悦；也许是一股深藏不露的怨恨，如果置之不理，日后定会威胁到你的安全。高等级的通情达理会让你彻底代入他者的立场。你会因他们的悲伤而哭泣，会为释放他们的愤怒而猛砸墙壁。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Empathy"],
    ),
    SkillDefinition(
        name="Authority",
        attribute=AttributeType.PSYCHE,
        description="Intimidate the public. Assert yourself.",
        lore_description="争强好胜鞭策你树立并反复强调自己在人群中的支配地位。它让你能够理解暴徒组织中的权力分配，让你懂得能把罪犯逼到何种地步，还会教导你如何控制各种局势。高等级的争强好胜总在要求获得尊重，哪怕是察觉到一丁点怠慢都会让你产生打断别人膝盖的冲动。如果争强好胜的等级过低，你这辈子都无法摆脱各种尴尬的处境。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Authority"],
    ),
    SkillDefinition(
        name="Esprit de Corps",
        attribute=AttributeType.PSYCHE,
        description="Connect to the Station. Understand cop culture.",
        lore_description="同舟共济是警务的精神：这是警魂。它让你能够理解自己同僚的兄弟姐妹——不仅仅是通过从搭档那里收到的微妙信号，他们在分局中工作的场景也会闪现在你眼前。高等级的同舟共济会让你成为警察队伍的核心。你不再仅仅是有能力、有意愿为搭档挡下一枪，你会在这种精神的激励下变得不得不舍己为人。倘若缺乏同舟共济的觉悟，你只能盲目行事。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Esprit de Corps"],
    ),
    SkillDefinition(
        name="Suggestion",
        attribute=AttributeType.PSYCHE,
        description="Charm men and women. Play the puppet-master.",
        lore_description="循循善诱呼吁通过软实力解决问题。只要能让他人想你之所想，你就不战而胜了。这项技能让你能够将想法植入他人的脑海。你可以让市民更喜欢你，你还能让帮派成员自相残杀。高等级的循循善诱会让你向所有人都献殷勤。与之相应，你对于来自他人的诱惑会更有抵抗力。但这套甜言蜜语和打探消息的魅惑方式会让你整个人都显得假惺惺的。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Suggestion"],
    ),
    # --- PHYSIQUE ---
    SkillDefinition(
        name="Endurance",
        attribute=AttributeType.PHYSIQUE,
        description="Take the blows. Don't let the world kill you.",
        lore_description="钢筋铁骨是你的新陈代谢与血液循环系统。它能提高你的生命值——本作中的两大生命资源之一。如果你能身中数枪而不死，谁还会在意你的枪法呢？高等级的钢筋铁骨能让你的头部承受数次重击，享受更大剂量的毒品，挺过几次心跳骤停——它能让你成为强者，尽情藐视那些无法坚持下去的弱者。钢筋铁骨等级过低的警察可能会举步维艰。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Endurance"],
    ),
    SkillDefinition(
        name="Pain Threshold",
        attribute=AttributeType.PHYSIQUE,
        description="Shrug off the pain. They'll have to hurt you more.",
        lore_description="坚忍不拔无视损伤，助你勇往直前，哪怕鲜血淋漓，无法站立，也能爬至痛苦的结局。它能抵消你本应受到的伤害。甚至能无视精神上的痛苦——例如伤心和孤独。此外，这些痛苦反而会成为你追寻的兴奋之源，你会渴望沉醉于其中。高等级的坚忍不拔会以一种极不健康的方式封闭自我，表现为强烈的自残行为。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Pain Threshold"],
    ),
    SkillDefinition(
        name="Physical Instrument",
        attribute=AttributeType.PHYSIQUE,
        description="Flex your muscles. Enjoy being healthy.",
        lore_description="强身健体指的不仅仅是你的肌肉和骨骼——还包括你有效运用它们的能力。它让你做得了俯卧撑、仰卧起坐，让你能挥出足以击倒对手的拳头，使出360度回旋踢。为了在这个物质世界中求生存、求发展，它是每个人的通用型解决方案。高等级的强身健体能够撞坏大门，扯断锁链，打碎骨头，还能让你尽情嘲笑做不到这些的弱鸡。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Physical Instrument"],
    ),
    SkillDefinition(
        name="Electrochemistry",
        attribute=AttributeType.PHYSIQUE,
        description="Go to party planet. Love and be loved by drugs.",
        lore_description="食髓知味是你内心深处的野兽，它渴望自由、放纵和享乐。它可以减轻你嗑药的副作用。还能让你更顺畅地调查一些三俗的事件——如果你需要了解嗑药导致的不良反应，或是和已经嗨翻天的某人交谈，或是深入理解性动力学，食髓知味随时乐意成为你的向导。高等级的食髓知味会让你沦为恣情纵欲之人——一个不思悔改的流氓。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Electrochemistry"],
    ),
    SkillDefinition(
        name="Shivers",
        attribute=AttributeType.PHYSIQUE,
        description="Raise the hair on your neck. Tune in to the city.",
        lore_description="温度下降之时，天人感应随之降临，你对周围环境的感知能力因此变得更加敏锐。它能让你听到城市本身，让你全身心融入到它的街道之中。这是一项超自然能力；古老的恶行会在当前再度上演，整座城市经历的每一幕都会呈现在你面前。但究竟是谁在对你诉说？高等级的天人感应会让你在外部世界表现得疯疯癫癫——倾听城市者，注定无视他人。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Shivers"],
    ),
    SkillDefinition(
        name="Half Light",
        attribute=AttributeType.PHYSIQUE,
        description="Let the body take control. Threaten people.",
        lore_description="疑神疑鬼是你的战斗或逃跑反应。它让你能够察觉到局势改变的趋势。它还会将明显的恐惧注入你的心脏——这种恐惧会驱使你赶在为时已晚之前抢先行动；这种恐惧也会让你惊吓到别人。这是一种会强迫你从目击者身上榨出最后一滴情报的侵略性。高等级的疑神疑鬼会让你与这个世界高度协调一致。这是永久的恐惧，你会害怕自己的影子。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Half Light"],
    ),
    # --- MOTORICS ---
    SkillDefinition(
        name="Hand/Eye Coordination",
        attribute=AttributeType.MOTORICS,
        description="Ready, aim and fire.",
        lore_description="眼明手巧热衷于你与飞在空中的物体互动。它让你能够接住黑帮老大抛出的硬币，让你的枪法百发百中，还能让你熟识各种枪械。想知道某把手枪的型号和性能吗？眼明手巧可助你一臂之力。高等级的眼明手巧会让你充满杀气——只要你有武器傍身。但只要你手持枪械，眼明手巧就会强迫你射击——就算这不是最理想的解决方式。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Hand/Eye Coordination"],
    ),
    SkillDefinition(
        name="Perception",
        attribute=AttributeType.MOTORICS,
        description="See, hear and smell everything. Let no detail go unnoticed.",
        lore_description="五感发达希望你向世界敞开胸怀——通过发挥全部实力的眼睛、耳朵和鼻子感受一切。它会让你留意到被他人忽视的细节：藏在糖罐里的小叠钞票；藏在地板下的罪犯留下的气味；嫌犯在声称自己毫无隐瞒之后发出的吞咽声。高等级的五感发达会捕捉物质世界中的每一丝细节——只有世间最强悍的心灵才能承受住这种密度的信息。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Perception"],
    ),
    SkillDefinition(
        name="Reaction Speed",
        attribute=AttributeType.MOTORICS,
        description="The quickest to react. An untouchable.",
        lore_description="反应速度是你身体与思维的灵活性。这是你的本能。它引导你躲避拳头、刀刃和子弹。还能躲避出其不意的口头攻击。你会因此变得更加适应都市的街头生活，永远不会被喷得无言以对。精神上的敏捷让你能够迅速联系各种琐碎的细节。高等级的反应速度会让你的反射神经变得异常发达。不过，身体赶在大脑之前行动可能会导致尚无恶意的局势迅速恶化。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Reaction Speed"],
    ),
    SkillDefinition(
        name="Savoir Faire",
        attribute=AttributeType.MOTORICS,
        description="Sneak under their noses. Dress to impress.",
        lore_description="鬼祟玲珑敦促你超越自我：你要到达迪斯科的境界。以萨马拉拳击的架势掠过人群，再以出人意料的杂技动作翻滚回原地。它让你的脚步悄无声息，让你的舞步令人心醉神迷，让你能在罪犯不知不觉中探囊取物，获取关键证据。高等级的鬼祟玲珑会让你成为酷炫之王——这就意味着成为瑞瓦肖最新潮的混球。在你准备秀翻全场之前，没人能看到你的身影。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Savoir Faire"],
    ),
    SkillDefinition(
        name="Interfacing",
        attribute=AttributeType.MOTORICS,
        description="Master machines. Pick locks and pockets.",
        lore_description="能工巧匠希望你与机器相连：运用机器，改进机器，因为这会让你成为更优秀的人类。它让你深入理解与机器的交互之道——例如如何修理锐影汽车的发动机，如何分析嫌犯用笔的姿势，或是如何重组电路。它甚至能让你神不知鬼不觉地从钥匙链上偷下几枚钥匙。高等级的能工巧匠会导致你与世隔绝——你都能与机器交谈了，为何还要在乎人类呢？",
        system_prompt=SKILL_SYSTEM_PROMPTS["Interfacing"],
    ),
    SkillDefinition(
        name="Composure",
        attribute=AttributeType.MOTORICS,
        description="Straighten your back. Keep your poker face.",
        lore_description="从容自若希望你不会崩溃：或者至少不要当众崩溃。它让你能摆出一副坚强的姿态。它助你对外界隐藏自己的情绪，并理解他人的肢体语言——即察觉他人从容自若外表之下的裂痕。只要你能按它的吩咐办事，就能维持住外表的体面。高等级的从容自若会强迫你挺胸收腹，保持表情严肃。即便是在夜深人静之时，你仍要被迫保持这副姿态。等级过低的从容自若会导致你总是成为第一个崩溃的家伙。",
        system_prompt=SKILL_SYSTEM_PROMPTS["Composure"],
    ),
]


def get_skill_definition(skill_name: str) -> SkillDefinition | None:
    for skill in SKILLS:
        if skill.name.lower() == skill_name.lower():
            return skill
    return None
