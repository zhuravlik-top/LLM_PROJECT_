from pydantic import BaseModel
from typing import List
from src.domain.entities.db.job_posting import JobPosting

class ChatbotResponse(BaseModel):
    answer: str
    job_postings: List[JobPosting]