"""Repository implementations package."""

from src.infrastructure.db.repositories.base_repo import BaseRepository
from src.infrastructure.db.repositories.job_posting_repo import JobPostingRepository

__all__ = ["BaseRepository", "JobPostingRepository"]