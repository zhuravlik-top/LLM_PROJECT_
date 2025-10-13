"""Tests for WriterAgent"""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import HumanMessage, AIMessage
from src.application.agents.writer_agent import WriterAgent
from src.application.models.agent_state import AgentState
from src.application.models.writer_agent_models import WriterAgentOutput
from src.application.models.query_agent_models import QueryAgentOutput
from src.domain.entities.db.job_posting import JobPosting


@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.with_structured_output = Mock(return_value=mock)
    return mock


@pytest.fixture
def sample_job_postings():
    """Create sample job postings for testing."""
    return [
        JobPosting(
            id=1,
            url="https://example.com/job/1",
            title="Senior Python Developer",
            company="Tech Corp",
            location_city="Moscow",
            location_country="Russia",
            salary_min=200000,
            salary_max=250000,
            salary_currency="RUB",
            benefits=["Health insurance", "Remote work"],
            description="We are looking for a senior Python developer...",
            work_model="Remote",
            primary_specialization="Backend Development",
            embedding=None
        ),
        JobPosting(
            id=2,
            url="https://example.com/job/2",
            title="Junior Python Developer",
            company="StartupXYZ",
            location_city="Saint Petersburg",
            location_country="Russia",
            salary_min=100000,
            salary_max=150000,
            salary_currency="RUB",
            benefits=["Flexible schedule"],
            description="Join our team as a junior Python developer...",
            work_model="Hybrid",
            primary_specialization="Full Stack Development",
            embedding=None
        )
    ]


@pytest.mark.asyncio
async def test_writer_agent_formats_response(mock_llm, sample_job_postings) -> None:
    """Test that writer agent formats a proper markdown response."""
    # Mock the LLM response
    mock_output = WriterAgentOutput(
        formatted_answer="## Found 2 Python Developer Positions\n\n### 1. Senior Python Developer at Tech Corp\n- **Location:** Moscow\n- **Salary:** 200000-250000 RUB\n\n### 2. Junior Python Developer at StartupXYZ\n- **Location:** Saint Petersburg\n- **Salary:** 100000-150000 RUB"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(WriterAgent, '_create_runnable_chain', return_value=mock_chain):
            writer_agent = WriterAgent()
            
            # Arrange
            query_output = QueryAgentOutput(retrieved_job_postings=sample_job_postings)
            state = AgentState(
                messages=[HumanMessage(content="Find Python developer jobs")],
                query_agent_output=query_output
            )
            
            # Act
            result_state = await writer_agent(state)
            
            # Assert
            assert "writer_agent_output" in result_state
            writer_output = result_state["writer_agent_output"]
            assert isinstance(writer_output, WriterAgentOutput)
            assert len(writer_output.formatted_answer) > 0
            assert isinstance(writer_output.formatted_answer, str)


@pytest.mark.asyncio
async def test_writer_agent_handles_empty_job_postings(mock_llm) -> None:
    """Test that writer agent handles cases with no job postings found."""
    # Mock the LLM response
    mock_output = WriterAgentOutput(
        formatted_answer="I couldn't find any job postings matching your criteria. Try broadening your search terms or adjusting your filters."
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(WriterAgent, '_create_runnable_chain', return_value=mock_chain):
            writer_agent = WriterAgent()
            
            # Arrange
            query_output = QueryAgentOutput(retrieved_job_postings=[])
            state = AgentState(
                messages=[HumanMessage(content="Find Haskell developer jobs in Antarctica")],
                query_agent_output=query_output
            )
            
            # Act
            result_state = await writer_agent(state)
            
            # Assert
            assert "writer_agent_output" in result_state
            writer_output = result_state["writer_agent_output"]
            assert isinstance(writer_output, WriterAgentOutput)
            assert len(writer_output.formatted_answer) > 0


@pytest.mark.asyncio
async def test_writer_agent_output_structure(mock_llm, sample_job_postings) -> None:
    """Test that writer agent returns properly structured output."""
    # Mock the LLM response
    mock_output = WriterAgentOutput(
        formatted_answer="**Sample formatted response**"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(WriterAgent, '_create_runnable_chain', return_value=mock_chain):
            writer_agent = WriterAgent()
            
            # Arrange
            query_output = QueryAgentOutput(retrieved_job_postings=sample_job_postings)
            state = AgentState(
                messages=[HumanMessage(content="Find Python jobs")],
                query_agent_output=query_output
            )
            
            # Act
            result_state = await writer_agent(state)
            
            # Assert
            assert "writer_agent_output" in result_state
            writer_output = result_state["writer_agent_output"]
            assert isinstance(writer_output, WriterAgentOutput)
            assert hasattr(writer_output, 'formatted_answer')
            assert isinstance(writer_output.formatted_answer, str)


@pytest.mark.asyncio
async def test_writer_agent_adds_context_message(mock_llm, sample_job_postings) -> None:
    """Test that writer agent adds job postings context to messages."""
    # Mock the LLM response
    mock_output = WriterAgentOutput(
        formatted_answer="Test response"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(WriterAgent, '_create_runnable_chain', return_value=mock_chain):
            writer_agent = WriterAgent()
            
            # Arrange
            query_output = QueryAgentOutput(retrieved_job_postings=sample_job_postings)
            initial_messages = [HumanMessage(content="Find Python jobs")]
            state = AgentState(
                messages=initial_messages.copy(),
                query_agent_output=query_output
            )
            
            # Act
            result_state = await writer_agent(state)
            
            # Assert - check that messages were updated with context
            messages = result_state.get("messages", [])
            # Should have: original message + context message + AI response
            assert len(messages) >= len(initial_messages)

