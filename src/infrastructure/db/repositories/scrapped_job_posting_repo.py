from typing import List, Optional
from sqlmodel import select
from src.domain.entities.db.scrapped_job_posting import ScrappedJobPosting
from src.infrastructure.db.repositories.base_repo import BaseRepository
from sqlmodel.ext.asyncio.session import AsyncSession

class ScrappedJobPostingRepository(BaseRepository[ScrappedJobPosting]):
    """Repository for ScrappedJobPosting entities with specialized methods."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, ScrappedJobPosting)

    async def get_unprocessed_with_description(self, limit: Optional[int] = None) -> List[ScrappedJobPosting]:
        """Get unprocessed job postings that have non-empty description."""
        query = select(ScrappedJobPosting).where(
            ScrappedJobPosting.description.is_not(None),
            ScrappedJobPosting.is_processed == False
        )
        if limit is not None:
            query = query.limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())