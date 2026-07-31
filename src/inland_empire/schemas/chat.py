from pydantic import BaseModel

from inland_empire.core.psyche_model import BaseAttributes, Thought


class ChatRequest(BaseModel):
    message: str
    env_context: dict | None = None


class InternalMonologue(BaseModel):
    skill_name: str
    attribute: str
    dice_roll: str
    passed: bool
    content: str
    intent: str = "None"
    original_lore: str = ""
    role: str = "free"
    confidence: float = 0.0
    world_claim: str = ""
    judgment: str = ""
    reasons: list[str] = []
    uncertainty: str = ""
    voice_line: str = ""
    emotional_function: str = ""


class ChatResponse(BaseModel):
    id: int
    reply: str
    internal_monologues: list[InternalMonologue]
    thoughts: list[Thought]
    attributes: BaseAttributes
    evolved_thought_id: str | None = None
    request_id: str
    turn_trace: dict | None = None


class RerollRequest(BaseModel):
    message_id: int
    skill_name: str


class RollbackRequest(BaseModel):
    message_id: int
