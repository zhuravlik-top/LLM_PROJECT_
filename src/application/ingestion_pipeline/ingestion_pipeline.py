"""Ingestion pipeline for parsing scrapped job postings into JobPosting."""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage

from src.application.agents.parser_agent import ParserAgent
from src.application.llm.llm_factory import get_embeddings_model
from src.application.models.agent_state import AgentState
from src.application.models.parser_agent_models import ParserAgentOutput
from src.domain.entities.db.job_posting import JobPosting
from src.domain.entities.db.scrapped_job_posting import ScrappedJobPosting
from src.infrastructure.db.postgres_utils import db_manager
from src.infrastructure.db.repositories.job_posting_repo import JobPostingRepository
from src.infrastructure.db.repositories.scrapped_job_posting_repo import (
    ScrappedJobPostingRepository,
)
from src.settings.app_settings import settings


logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Pipeline that ingests from `ScrappedJobPosting`, parses, and upserts `JobPosting`."""

    def __init__(
        self, 
        parser_agent: Optional[ParserAgent] = None,
        embeddings_model: Optional[Embeddings] = None
    ) -> None:
        self._parser_agent: ParserAgent = parser_agent or ParserAgent()
        self._embeddings_model: Embeddings = embeddings_model or get_embeddings_model(
            settings.EMBEDDINGS_PROVIDER, 
            settings.EMBEDDINGS_MODEL
        )
        logger.info("Initialized IngestionPipeline with embeddings provider: %s", settings.EMBEDDINGS_PROVIDER)

    async def run(self, limit: Optional[int] = None) -> List[JobPosting]:
        """Run ingestion. Returns number of processed postings."""
        # Ensure database tables exist before processing
        await db_manager.ensure_tables_exist()
        
        scrapped: List[ScrappedJobPosting] = []
        to_upsert: List[JobPosting] = []

        async with db_manager.get_uow() as uow:
            scrapped_repo = ScrappedJobPostingRepository(uow.session)
            job_repo = JobPostingRepository(uow.session)

            scrapped = await scrapped_repo.get_unprocessed_with_description(limit=limit)
            logger.info("Found %s unprocessed scrapped postings with non-empty description", len(scrapped))
            if not scrapped:
                logger.warning("No unprocessed scrapped postings with non-empty description found")
                return []

            for sp in scrapped:
                logger.info("Parsing description for %s - %s...", sp.id, sp.description[:100])
                parsed = await self._parse_description(sp.description or "")
                logger.info("Parsed description for %s: %s", sp.id, parsed)
                
                # Generate embedding for the description
                logger.info("Generating embedding for job posting %s", sp.id)
                embedding = await self._generate_embedding(sp.description or "")
                logger.info("Embedding generated for %s, dimension: %s", sp.id, len(embedding))
                
                to_upsert.append(self._build_job_posting(sp, parsed, embedding))

            # Upsert in bulk by unique 'url'
            await job_repo.upsert(to_upsert, unique_fields=["url"]) 
            
            # Mark all processed scrapped postings as processed
            for sp in scrapped:
                sp.is_processed = True
                await scrapped_repo.upsert(sp, unique_fields=["id"])
            
            await uow.commit()
            logger.info("Successfully processed and marked %s job postings", len(scrapped))

        return to_upsert

    async def _parse_description(self, description: str) -> ParserAgentOutput:
        state: AgentState = {"messages": [HumanMessage(content=description)]}
        updated = await self._parser_agent(state)
        result = updated.get("parser_output")
        if result is None:
            raise ValueError("ParserAgent did not return parser_output in state")
        return result

    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for the given text."""
        embedding = await self._embeddings_model.aembed_query(text)
        return embedding

    def _build_job_posting(
        self, 
        scrapped: ScrappedJobPosting, 
        parsed: ParserAgentOutput,
        embedding: List[float]
    ) -> JobPosting:
        # Select primary specialization by highest score (fallback to first)
        primary = None
        if parsed.specializations:
            primary = max(parsed.specializations, key=lambda s: s.score).specialization.value

        # Extract education fields from EducationDescription object
        education_level = None
        education_field = None
        if parsed.requirements.education:
            education_level = parsed.requirements.education.education_level.value if parsed.requirements.education.education_level else None
            education_field = parsed.requirements.education.education_field

        # Parse location into city, state, country
        location_city, location_state, location_country = self._parse_location(scrapped.location or "")

        return JobPosting(
            url=scrapped.job_url_direct or scrapped.job_url or "",
            title=scrapped.title or "",
            description=scrapped.description or "",
            company=scrapped.company or (scrapped.site or ""),
            location_city=location_city,
            location_state=location_state,
            location_country=location_country,
            embedding=embedding,
            salary_min=parsed.salary.min_salary,
            salary_max=parsed.salary.max_salary,
            salary_currency=parsed.salary.currency,
            primary_specialization=primary,
            specializations=[s.specialization.value for s in parsed.specializations],
            benefits=parsed.benefits,
            responsibilities=parsed.responsibilities,
            requirements_years_of_experience=parsed.requirements.years_of_experience,
            requirements_education_level=education_level,
            requirements_education_field=education_field,
            requirements_technical=parsed.requirements.technical_skills,
            requirements_soft=parsed.requirements.soft_skills,
            requirements_other=parsed.requirements.other_requirements,
            requirements_language=parsed.requirements.language,
            work_model=parsed.work_model.work_model.value if parsed.work_model.work_model else None,
            work_model_description=parsed.work_model.description,
        )

    def _parse_location(self, location: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Parse location string into city, state, and country components."""
        if not location:
            return None, None, None
        
        # Split by comma and clean up whitespace
        parts = [part.strip() for part in location.split(",")]
        
        # Common patterns:
        # "City, State, Country" -> 3 parts
        # "City, Country" -> 2 parts  
        # "City" -> 1 part
        
        city = parts[0] if len(parts) >= 1 else None
        
        if len(parts) == 3:
            state = parts[1]
            country = parts[2]
        elif len(parts) == 2:
            state = None
            country = parts[1]
        else:
            state = None
            country = None
            
        return city, state, country



