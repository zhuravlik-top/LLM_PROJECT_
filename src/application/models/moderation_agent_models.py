from pydantic import BaseModel, Field
from src.application.models.base_agent_models import BaseAgentOutput, BaseAgentInput


class ModerationAgentInput(BaseAgentInput):
    pass


class ModerationAgentOutput(BaseAgentOutput):
    is_relevant: bool = Field(description="Whether the query is relevant to job postings")
    reason: str = Field(description="Reason for the decision")

