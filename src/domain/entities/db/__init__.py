"""Database entities package."""

from src.domain.entities.db.job_posting import JobPosting
from src.domain.entities.db.job_posting_raw import JobPostingRaw
from src.domain.entities.db.scrapped_job_posting import ScrappedJobPosting
from src.domain.entities.db.chat import Chat
from src.domain.entities.db.chat_message import ChatMessage

__all__ = [
    "JobPosting",
    "JobPostingRaw", 
    "ScrappedJobPosting",
    "Chat",
    "ChatMessage"
]

