"""JobPosting repository with specialized methods for job posting operations."""

from typing import List, Optional, Tuple, Union
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from src.infrastructure.db.repositories.base_repo import BaseRepository
from src.domain.entities.db.job_posting import JobPosting
import numpy as np


class JobPostingRepository(BaseRepository[JobPosting]):
    """Repository for JobPosting entities with specialized methods."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, JobPosting)

    async def vector_search(
        self, 
        query_vector: Union[List[float], np.ndarray], 
        limit: int = 10, 
        similarity_threshold: Optional[float] = None
    ) -> List[JobPosting]:
        query = (
            select(
                JobPosting.id,
                JobPosting.title,
                JobPosting.description,
                JobPosting.company,
                JobPosting.location,
                JobPosting.url,
            )
            .where(JobPosting.description != "")
            .where(func.length(JobPosting.description) > 1000)
            .where(JobPosting.embedding.cosine_distance(query_vector) <= similarity_threshold)
            .order_by(JobPosting.embedding.cosine_distance(query_vector))
            .limit(limit)
        )

        result = await self.session.execute(query)
        return result.all()
