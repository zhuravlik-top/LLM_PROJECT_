from pydantic import BaseModel
from typing import List, Any
from src.domain.entities.db.job_posting import JobPosting

class ChatbotResponse(BaseModel):
    answer: str
    data: Any