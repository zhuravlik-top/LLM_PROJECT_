"""Vector search tool for semantic similarity search in job postings."""

import logging
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
from langchain.schema import Document
from src.infrastructure.db.repositories.job_posting_repo import JobPostingRepository
from typing import Optional
from src.settings.app_settings import get_settings
import numpy as np
from langchain_core.embeddings import Embeddings
from src.infrastructure.db.postgres_utils import db_manager
from pydantic import PrivateAttr
from src.application.llm.llm_factory import get_embeddings_model
from src.domain.entities.db.job_posting import JobPosting

logger = logging.getLogger(__name__)


class JobPostingVectorSearchInput(BaseModel):
    """Input schema for vector search tool."""
    query: str = Field(
        min_length=1,
        description="The query to search for similarity"
    )


class JobPostingVectorSearchTool(BaseTool):
    """Tool for performing vector similarity search on job postings."""
    
    name: str = "vector_search"
    description: str = (
        "Search for similar job postings using vector embeddings and cosine similarity. "
        "Use this tool to find job postings that are semantically similar to a given query vector. "
        "Results are based solely on semantic similarity to the user query."
    )
    args_schema: type[BaseModel] = JobPostingVectorSearchInput
    
    async def _arun(
        self, 
        query: str, 
        **kwargs
    ) -> str:
        """Execute vector search and return matching job postings with all fields except description."""
        try:
            logger.info("Vector search tool called with query: %s", query)

            settings = get_settings()
            embedding_model = get_embeddings_model(settings.EMBEDDINGS_PROVIDER, settings.EMBEDDINGS_MODEL)

            # Generate query embedding asynchronously to avoid blocking
            query_vector = await embedding_model.aembed_query(query)
            logger.info("Query embedding generated, dimension: %s", len(query_vector))
            
            # Perform vector search within a UnitOfWork so session/transaction is scoped
            # Using the global db_manager instance. Allow test injection of repo.
            logger.info("Starting database vector search")
                
            async with db_manager.get_uow() as uow:
                repo = JobPostingRepository(uow.session)  # type: ignore[arg-type]
                job_posting_ids = await repo.vector_search(
                    query_vector=query_vector,
                    limit=settings.LIMIT,
                    similarity_threshold=settings.SIMILARITY_THRESHOLD,
                )
                
                # Get full job postings by IDs
                job_postings = await repo.get_by_ids(job_posting_ids)
            
            logger.info("Vector search completed, found %s results", len(job_postings))

            # Return all meaningful fields except description and embedding
            import json
            job_postings_data = [jp.model_dump(exclude={'embedding', 'description'}) for jp in job_postings]
            return json.dumps(job_postings_data, ensure_ascii=False)
        
        except Exception as e:
            logger.exception("Vector search tool failed with error: %s", str(e))
            raise RuntimeError(f"Vector search failed: {str(e)}") from e

    def _run(
        self, 
        query: str, 
        **kwargs
    ) -> List[JobPosting]:
        """Sync version of vector search."""
        raise NotImplementedError("Sync version of vector search is not implemented.")
