"""Tests for IngestionPipeline."""

import pytest
from unittest.mock import AsyncMock, Mock, patch

from src.application.ingestion_pipeline.ingestion_pipeline import IngestionPipeline
from src.application.models.parser_agent_models import (
    ParserAgentOutput,
    Salary,
    Requirements,
    Specialization,
    SpecializationScore,
    WorkModelDescription,
    WorkModel,
    EducationDescription,
    EducationLevel,
)
from src.domain.entities.db.scrapped_job_posting import ScrappedJobPosting


def _make_parsed_output() -> ParserAgentOutput:
    return ParserAgentOutput(
        specializations=[
            SpecializationScore(
                specialization=Specialization.PYTHON_BACKEND_DEVELOPER,
                score=90,
                reason="mentions Python, FastAPI"
            ),
            SpecializationScore(
                specialization=Specialization.DATA_ENGINEER,
                score=60,
                reason="mentions data processing"
            )
        ],
        salary=Salary(min_salary=3000, max_salary=5000, currency="USD"),
        benefits=["Health insurance", "Flexible hours", "Remote work"],
        responsibilities=["Develop backend APIs", "Design system architecture", "Code reviews"],
        requirements=Requirements(
            years_of_experience=3,
            education=EducationDescription(education_level=EducationLevel.BACHELOR, education_field="Computer Science"),
            technical_skills=["Python", "FastAPI"],
            soft_skills=["communication"],
            language="English",
            other_requirements=["B2 English"],
        ),
        work_model=WorkModelDescription(
            work_model=WorkModel.REMOTE,
            description="Fully remote position"
        ),
    )


@pytest.mark.asyncio
async def test_ingestion_pipeline_basic_flow() -> None:
    # Mock parser agent to return parser output
    parser = AsyncMock()
    parser.return_value = {"parser_output": _make_parsed_output()}

    # Mock embeddings model
    embeddings_mock = Mock()
    embeddings_mock.aembed_query = AsyncMock(return_value=[0.1] * 1536)

    pipeline = IngestionPipeline(parser_agent=parser, embeddings_model=embeddings_mock)

    sp = ScrappedJobPosting(
        id="1",
        site="site",
        job_url="https://example/job",
        job_url_direct=None,
        title="Python Dev",
        company="ACME",
        location="Berlin, Germany",
        description="We need Python with FastAPI",
        is_processed=False,
    )

    with patch("src.application.ingestion_pipeline.ingestion_pipeline.db_manager") as mock_db_manager, \
         patch("src.application.ingestion_pipeline.ingestion_pipeline.ScrappedJobPostingRepository") as MockScrRepo, \
         patch("src.application.ingestion_pipeline.ingestion_pipeline.JobPostingRepository") as MockJobRepo:

        mock_uow = AsyncMock()
        mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
        mock_uow.__aexit__ = AsyncMock()
        mock_uow.session = Mock()
        mock_uow.commit = AsyncMock()
        mock_db_manager.get_uow = Mock(return_value=mock_uow)
        mock_db_manager.ensure_tables_exist = AsyncMock()

        scr_repo = Mock()
        scr_repo.get_unprocessed_with_description = AsyncMock(return_value=[sp])
        scr_repo.update = AsyncMock()
        MockScrRepo.return_value = scr_repo

        job_repo = Mock()
        job_repo.upsert = AsyncMock()
        MockJobRepo.return_value = job_repo

        processed = await pipeline.run(limit=1)

        assert len(processed) == 1
        assert processed[0].primary_specialization == "python backend developer"
        assert processed[0].specializations == ["python backend developer", "data engineer"]
        assert processed[0].benefits == ["Health insurance", "Flexible hours", "Remote work"]
        assert processed[0].responsibilities == ["Develop backend APIs", "Design system architecture", "Code reviews"]
        assert processed[0].location_city == "Berlin"
        assert processed[0].location_country == "Germany"
        assert processed[0].location_state is None
        assert processed[0].embedding is not None
        assert len(processed[0].embedding) == 1536
        
        # Verify the scrapped posting was marked as processed
        assert sp.is_processed is True
        scr_repo.upsert.assert_called_once()
        
        job_repo.upsert.assert_called_once()
        mock_db_manager.ensure_tables_exist.assert_called_once()
        embeddings_mock.aembed_query.assert_called_once()


@pytest.mark.asyncio
async def test_ingestion_pipeline_no_unprocessed_postings() -> None:
    """Test pipeline returns empty list when no unprocessed postings found."""
    parser = Mock()
    embeddings_mock = Mock()
    
    pipeline = IngestionPipeline(parser_agent=parser, embeddings_model=embeddings_mock)
    
    with patch("src.application.ingestion_pipeline.ingestion_pipeline.db_manager") as mock_db_manager, \
         patch("src.application.ingestion_pipeline.ingestion_pipeline.ScrappedJobPostingRepository") as MockScrRepo, \
         patch("src.application.ingestion_pipeline.ingestion_pipeline.JobPostingRepository") as MockJobRepo:

        mock_uow = AsyncMock()
        mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
        mock_uow.__aexit__ = AsyncMock()
        mock_uow.session = Mock()
        mock_db_manager.get_uow = Mock(return_value=mock_uow)
        mock_db_manager.ensure_tables_exist = AsyncMock()

        scr_repo = Mock()
        scr_repo.get_unprocessed_with_description = AsyncMock(return_value=[])
        MockScrRepo.return_value = scr_repo

        job_repo = Mock()
        MockJobRepo.return_value = job_repo

        processed = await pipeline.run(limit=1)

        assert len(processed) == 0
        job_repo.upsert.assert_not_called()
        mock_db_manager.ensure_tables_exist.assert_called_once()


def test_parse_location_with_city_state_country() -> None:
    """Test parsing location with city, state, and country."""
    # Mock embeddings model
    embeddings_mock = Mock()
    pipeline = IngestionPipeline(embeddings_model=embeddings_mock)
    
    city, state, country = pipeline._parse_location("San Francisco, California, USA")
    assert city == "San Francisco"
    assert state == "California"
    assert country == "USA"


def test_parse_location_with_city_country() -> None:
    """Test parsing location with city and country."""
    # Mock embeddings model
    embeddings_mock = Mock()
    pipeline = IngestionPipeline(embeddings_model=embeddings_mock)
    
    city, state, country = pipeline._parse_location("Berlin, Germany")
    assert city == "Berlin"
    assert state is None
    assert country == "Germany"


def test_parse_location_with_city_only() -> None:
    """Test parsing location with only city."""
    # Mock embeddings model
    embeddings_mock = Mock()
    pipeline = IngestionPipeline(embeddings_model=embeddings_mock)
    
    city, state, country = pipeline._parse_location("Remote")
    assert city == "Remote"
    assert state is None
    assert country is None


def test_parse_location_empty() -> None:
    """Test parsing empty location."""
    # Mock embeddings model
    embeddings_mock = Mock()
    pipeline = IngestionPipeline(embeddings_model=embeddings_mock)
    
    city, state, country = pipeline._parse_location("")
    assert city is None
    assert state is None
    assert country is None



