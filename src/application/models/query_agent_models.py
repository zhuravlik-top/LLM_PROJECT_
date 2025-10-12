from pydantic import BaseModel
from typing import List
from src.domain.entities.db.job_posting import JobPosting
from src.application.models.base_agent_models import BaseAgentOutput, BaseAgentInput

class QueryAgentInput(BaseAgentInput):
    pass

class QueryAgentOutputIds(BaseModel):
    ids: List[int]

class QueryAgentOutput(BaseAgentOutput):
    retrieved_job_postings: List[JobPosting]