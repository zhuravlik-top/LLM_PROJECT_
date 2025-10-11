from pydantic import BaseModel
from typing import List
from src.domain.entities.internal.job_posting_response import JobPostingResponse

class ChatbotResponse(BaseModel):
    answer: str
    job_postings: List[JobPostingResponse]