"""JobPosting repository with specialized methods for job posting operations."""

from typing import List, Optional, Tuple, Union
from sqlalchemy import select, func, text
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
    ) -> List[int]:
        """Perform vector similarity search and return only job posting IDs."""
        query = (
            select(JobPosting.id)
            .where(func.length(JobPosting.description) > 1000)
            .where(JobPosting.embedding.cosine_distance(query_vector) <= similarity_threshold)
            .order_by(JobPosting.embedding.cosine_distance(query_vector))
            .limit(limit)
        )

        result = await self.session.execute(query)
        return [row[0] for row in result.all()]

    async def sql_select_ids(self, sql_query: str, max_limit: int = 50) -> List[int]:
        """Execute a safe SELECT that yields job posting IDs.

        The provided SQL must be a read-only SELECT. This method enforces basic
        safety constraints and applies an upper bound on the number of returned rows.

        Expected forms:
        - "SELECT id FROM <table_or_view> WHERE ... LIMIT ..."
        - "SELECT id FROM (<complex select ...>) AS sub LIMIT ..."

        Args:
            sql_query: Raw SQL text expected to return a single column "id".
            max_limit: Maximum number of IDs to return regardless of the query LIMIT.

        Returns:
            List of integer IDs.
        """
        if not isinstance(sql_query, str) or not sql_query.strip():
            return []

        normalized = sql_query.strip().strip(";")
        # Basic read-only and table scoping checks
        forbidden = [";", "--", "/*", "*/", " DROP ", " DELETE ", " UPDATE ", " INSERT ", " ALTER ", " TRUNCATE ", " CREATE "]
        upper_sql = f" {normalized.upper()} "
        if not upper_sql.lstrip().startswith(" SELECT "):
            raise ValueError("Only SELECT queries are allowed")
        if any(token in upper_sql for token in forbidden):
            raise ValueError("Forbidden token detected in SQL query")

        # Enforce hard cap via wrapper SELECT
        wrapped = f"SELECT id FROM ({normalized}) AS sub LIMIT :max_limit"
        stmt = text(wrapped).bindparams(max_limit=max_limit)
        result = await self.session.execute(stmt)
        rows = result.all()
        ids: List[int] = []
        for row in rows:
            # Support row as tuple or mapping depending on dialect
            value = row[0] if isinstance(row, tuple) else getattr(row, "id", None)
            if value is not None:
                try:
                    ids.append(int(value))
                except Exception:
                    continue
        return ids
