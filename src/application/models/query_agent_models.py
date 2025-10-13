from pydantic import BaseModel
from src.application.models.base_agent_models import BaseAgentOutput, BaseAgentInput

class QueryAgentInput(BaseAgentInput):
    pass

class QueryAgentOutput(BaseAgentOutput):
    formatted_answer: str