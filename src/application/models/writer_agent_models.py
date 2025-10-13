from pydantic import BaseModel
from src.application.models.base_agent_models import BaseAgentOutput, BaseAgentInput


class WriterAgentInput(BaseAgentInput):
    pass


class WriterAgentOutput(BaseAgentOutput):
    formatted_answer: str


