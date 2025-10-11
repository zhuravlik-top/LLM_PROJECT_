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
    def sample_job_posting_row(self):
        """Create a sample database row for testing."""
        row = Mock()
        row.id = "job-123"
        row.title = "Python Developer"
        row.company = "TechCorp"
        row.location = "Moscow"
        row.url = "https://example.com/job/1"
        row.description = "We are looking for a Python developer with experience in Django and Flask."
        return row
    
    def test_tool_initialization(self):
        """Test that VectorSearchTool initializes correctly."""
        tool = VectorSearchTool()
        assert tool.name == "vector_search"
        assert "vector embeddings and cosine similarity" in tool.description
    
    @pytest.mark.asyncio
    async def test_vector_search_success(self, sample_job_posting_row):
        """Test successful vector search execution."""
        # Create tool
        tool = VectorSearchTool()
        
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
            mock_embeddings.embed_query = Mock(return_value=[0.2] * 1536)
            mock_embed_model.return_value = mock_embeddings
            
            mock_uow = AsyncMock()
            mock_repo = Mock(spec=JobPostingRepository)
            mock_repo.vector_search = AsyncMock(return_value=[sample_job_posting_row])
            
            mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
            mock_uow.__aexit__ = AsyncMock()
            mock_uow.session = Mock()
            
            mock_db_manager.get_uow = Mock(return_value=mock_uow)
            
            # Patch JobPostingRepository to return our mock
            with patch('src.application.tools.job_posting_vector_search_tool.JobPostingRepository', return_value=mock_repo):
                # Act
                result = await tool._arun(query="python developer")
            
            # Assert
            assert "job-123" in result
            mock_repo.vector_search.assert_called_once()
    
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
            mock_embeddings.embed_query = Mock(return_value=[0.2] * 1536)
            mock_embed_model.return_value = mock_embeddings
            
            mock_uow = AsyncMock()
            mock_repo = Mock(spec=JobPostingRepository)
            mock_repo.vector_search = AsyncMock(return_value=[])
            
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
    
    @pytest.fixture
    def sample_job_posting_row(self):
        """Create a sample database row for testing."""
        row = Mock()
        row.id = "job-456"
        row.title = "Senior Python Developer"
        row.company = "TechCorp"
        row.location = "Moscow, Russia"
        row.url = "https://example.com/job/1"
        row.description = "We are looking for a senior Python developer."
        return row
    
    @pytest.mark.asyncio
    async def test_vector_search_basic(self, repo, sample_job_posting_row):
        """Test basic vector search."""
        # Mock the session execute method
        mock_result = Mock()
        mock_result.all = Mock(return_value=[sample_job_posting_row])
        repo.session.execute = AsyncMock(return_value=mock_result)
        
        query_vector = [0.2] * 1536
        results = await repo.vector_search(
            query_vector=query_vector,
            limit=5,
            similarity_threshold=0.7
        )
        
        repo.session.execute.assert_called_once()
        assert len(results) == 1
        assert results[0].id == "job-456"
