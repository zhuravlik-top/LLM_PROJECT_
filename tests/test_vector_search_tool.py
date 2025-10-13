"""Tests for vector search tool functionality."""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from typing import List
from sqlmodel import Session

from src.application.tools.job_posting_vector_search_tool import (
    JobPostingVectorSearchTool as VectorSearchTool,
    JobPostingVectorSearchInput as VectorSearchInput,
)
from src.infrastructure.db.repositories.job_posting_repo import JobPostingRepository
from src.domain.entities.db.job_posting import JobPosting


class TestVectorSearchTool:
    """Test cases for VectorSearchTool."""
    
    @pytest.fixture
    def sample_job_posting_ids(self):
        """Create sample job posting IDs for testing."""
        return [123, 456, 789]
    
    def test_tool_initialization(self):
        """Test that VectorSearchTool initializes correctly."""
        tool = VectorSearchTool()
        assert tool.name == "vector_search"
        assert "vector embeddings and cosine similarity" in tool.description
    
    @pytest.mark.asyncio
    async def test_vector_search_success(self, sample_job_posting_ids):
        """Test successful vector search execution."""
        # Create tool
        tool = VectorSearchTool()
        
        # Create sample job postings
        sample_job_postings = [
            JobPosting(
                id=123,
                url="https://example.com/job1",
                title="Python Developer",
                description="We need a Python developer",
                company="ACME Corp",
                location_city="Berlin",
                location_country="Germany",
                salary_min=3000,
                salary_max=5000,
                salary_currency="USD"
            ),
            JobPosting(
                id=456,
                url="https://example.com/job2",
                title="Senior Python Developer",
                description="Senior position",
                company="Tech Inc",
                location_city="Warsaw",
                location_country="Poland",
                salary_min=4000,
                salary_max=6000,
                salary_currency="EUR"
            )
        ]
        
        # Mock dependencies
        with patch('src.application.tools.job_posting_vector_search_tool.get_settings') as mock_settings, \
             patch('src.application.tools.job_posting_vector_search_tool.get_embeddings_model') as mock_embed_model, \
             patch('src.application.tools.job_posting_vector_search_tool.db_manager') as mock_db_manager:
            
            # Setup mocks
            mock_settings_instance = Mock()
            mock_settings_instance.EMBEDDINGS_PROVIDER = "openai"
            mock_settings_instance.EMBEDDINGS_MODEL = "text-embedding-3-small"
            mock_settings_instance.LIMIT = 10
            mock_settings_instance.SIMILARITY_THRESHOLD = 0.7
            mock_settings.return_value = mock_settings_instance
            
            mock_embeddings = Mock()
            mock_embeddings.aembed_query = AsyncMock(return_value=[0.2] * 1536)
            mock_embed_model.return_value = mock_embeddings
            
            mock_uow = AsyncMock()
            mock_repo = Mock(spec=JobPostingRepository)
            mock_repo.vector_search = AsyncMock(return_value=sample_job_posting_ids)
            mock_repo.get_by_ids = AsyncMock(return_value=sample_job_postings)
            
            mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
            mock_uow.__aexit__ = AsyncMock()
            mock_uow.session = Mock()
            
            mock_db_manager.get_uow = Mock(return_value=mock_uow)
            
            # Patch JobPostingRepository to return our mock
            with patch('src.application.tools.job_posting_vector_search_tool.JobPostingRepository', return_value=mock_repo):
                # Act
                result = await tool._arun(query="python developer")
            
            # Assert - tool now returns full job posting data as JSON
            assert "123" in result
            assert "456" in result
            assert "Python Developer" in result
            assert "ACME Corp" in result
            mock_repo.vector_search.assert_called_once()
            mock_repo.get_by_ids.assert_called_once_with(sample_job_posting_ids)
    
    @pytest.mark.asyncio
    async def test_vector_search_empty_results(self):
        """Test vector search with no results."""
        tool = VectorSearchTool()
        
        with patch('src.application.tools.job_posting_vector_search_tool.get_settings') as mock_settings, \
             patch('src.application.tools.job_posting_vector_search_tool.get_embeddings_model') as mock_embed_model, \
             patch('src.application.tools.job_posting_vector_search_tool.db_manager') as mock_db_manager:
            
            # Setup mocks
            mock_settings_instance = Mock()
            mock_settings_instance.EMBEDDINGS_PROVIDER = "openai"
            mock_settings_instance.EMBEDDINGS_MODEL = "text-embedding-3-small"
            mock_settings_instance.LIMIT = 10
            mock_settings_instance.SIMILARITY_THRESHOLD = 0.7
            mock_settings.return_value = mock_settings_instance
            
            mock_embeddings = Mock()
            mock_embeddings.aembed_query = AsyncMock(return_value=[0.2] * 1536)
            mock_embed_model.return_value = mock_embeddings
            
            mock_uow = AsyncMock()
            mock_repo = Mock(spec=JobPostingRepository)
            mock_repo.vector_search = AsyncMock(return_value=[])
            mock_repo.get_by_ids = AsyncMock(return_value=[])
            
            mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
            mock_uow.__aexit__ = AsyncMock()
            mock_uow.session = Mock()
            
            mock_db_manager.get_uow = Mock(return_value=mock_uow)
            
            with patch('src.application.tools.job_posting_vector_search_tool.JobPostingRepository', return_value=mock_repo):
                # Act
                result = await tool._arun(query="golang developer")
            
            # Assert
            assert result == "[]"
    
    def test_vector_search_input_validation(self):
        """Test VectorSearchInput validation."""
        # Valid input - only query is required now
        valid_input = VectorSearchInput(query="test")
        assert valid_input.query == "test"
        
        # Empty query should fail
        with pytest.raises(ValueError):
            VectorSearchInput(query="")


class TestJobPostingRepository:
    """Test cases for JobPostingRepository vector search methods."""
    
    @pytest.fixture
    def mock_session(self):
        """Create a mock SQLModel session."""
        return AsyncMock(spec=Session)
    
    @pytest.fixture
    def repo(self, mock_session):
        """Create a JobPostingRepository with mocked session."""
        return JobPostingRepository(mock_session)
    
    @pytest.mark.asyncio
    async def test_vector_search_basic(self, repo):
        """Test basic vector search."""
        # Mock the session execute method to return ID tuples
        mock_result = Mock()
        mock_result.all = Mock(return_value=[(456,), (789,), (123,)])
        repo.session.execute = AsyncMock(return_value=mock_result)
        
        query_vector = [0.2] * 1536
        results = await repo.vector_search(
            query_vector=query_vector,
            limit=5,
            similarity_threshold=0.7
        )
        
        repo.session.execute.assert_called_once()
        assert len(results) == 3
        assert results[0] == 456
        assert results[1] == 789
        assert results[2] == 123
