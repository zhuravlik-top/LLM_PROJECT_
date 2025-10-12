"""Tests for QueryAgent"""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from src.application.agents.query_agent import QueryAgent
from src.application.models.agent_state import AgentState
from src.application.models.query_agent_models import QueryAgentOutput
from src.domain.entities.db.job_posting import JobPosting


@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.bind_tools = Mock(return_value=mock)
    return mock


@pytest.fixture
def mock_tool():
    """Create a mock tool for testing."""
    tool = Mock()
    tool.name = "vector_search"
    tool.description = "Search for job postings using vector embeddings"
    return tool


@pytest.fixture
def sample_job_postings():
    """Create sample job postings for testing."""
    return [
        JobPosting(
            id=1,
            url="https://example.com/job1",
            title="Python Developer",
            description="We need a Python developer",
            company="ACME Corp",
            location_city="Berlin",
            location_country="Germany",
            embedding=[0.1] * 1536,
            salary_min=3000,
            salary_max=5000,
            salary_currency="USD",
            primary_specialization="python backend developer",
            specializations=["python backend developer"],
            benefits=["Health insurance"],
            responsibilities=["Develop APIs"],
            requirements_years_of_experience=3,
            requirements_education_level="bachelor",
            requirements_education_field="Computer Science",
            requirements_technical=["Python", "FastAPI"],
            requirements_soft=["communication"],
            requirements_other=["English B2+"],
            requirements_language="English",
            work_model="remote",
            work_model_description="Fully remote"
        ),
        JobPosting(
            id=2,
            url="https://example.com/job2",
            title="Data Scientist",
            description="Looking for a data scientist",
            company="Tech Inc",
            location_city="Warsaw",
            location_country="Poland",
            embedding=[0.2] * 1536,
            salary_min=4000,
            salary_max=6000,
            salary_currency="EUR",
            primary_specialization="data scientist",
            specializations=["data scientist"],
            benefits=["Remote work"],
            responsibilities=["Build ML models"],
            requirements_years_of_experience=2,
            requirements_education_level="master",
            requirements_education_field="Data Science",
            requirements_technical=["Python", "TensorFlow"],
            requirements_soft=["problem-solving"],
            requirements_other=[],
            requirements_language="English",
            work_model="hybrid",
            work_model_description="Hybrid work"
        )
    ]


@pytest.mark.asyncio
async def test_query_agent_tool_call_request(mock_llm, mock_tool) -> None:
    """Test that query agent correctly requests tool calls."""
    # Create a proper tool call dictionary
    mock_tool_call = {
        "name": "vector_search",
        "args": {"query": "python developer"},
        "id": "call_123",
        "type": "tool_call"
    }
    
    mock_ai_message = AIMessage(content="", tool_calls=[mock_tool_call])
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain that returns a message with tool calls
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            query_agent = QueryAgent(tools=[mock_tool])
            
            # Arrange
            state = AgentState(
                messages=[HumanMessage(content="Find me Python developer jobs")]
            )
            
            # Act
            result_state = await query_agent(state)
            
            # Assert
            # When tool calls are requested, the state should contain the AI message with tool calls
            assert len(result_state["messages"]) == 2  # Original + AI response
            assert isinstance(result_state["messages"][-1], AIMessage)
            assert len(result_state["messages"][-1].tool_calls) == 1
            # Tool calls can be accessed as dict or object attributes
            tool_call = result_state["messages"][-1].tool_calls[0]
            assert tool_call["name"] == "vector_search" if isinstance(tool_call, dict) else tool_call.name == "vector_search"


@pytest.mark.asyncio
async def test_query_agent_final_answer_with_ids(mock_llm, mock_tool, sample_job_postings) -> None:
    """Test that query agent correctly processes final answer with job IDs."""
    # Mock the final response from LLM with job IDs
    mock_ai_message = AIMessage(content='{"ids": [1, 2]}')
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            # Mock database access
            with patch('src.infrastructure.db.postgres_utils.db_manager') as mock_db_manager:
                mock_uow = AsyncMock()
                mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
                mock_uow.__aexit__ = AsyncMock()
                mock_uow.session = Mock()
                mock_db_manager.get_uow = Mock(return_value=mock_uow)
                
                with patch('src.infrastructure.db.repositories.job_posting_repo.JobPostingRepository') as MockRepo:
                    mock_repo = Mock()
                    mock_repo.get_by_ids = AsyncMock(return_value=sample_job_postings)
                    MockRepo.return_value = mock_repo
                    
                    query_agent = QueryAgent(tools=[mock_tool])
                    
                    # Arrange - state after tool execution
                    state = AgentState(
                        messages=[
                            HumanMessage(content="Find Python developer jobs"),
                            AIMessage(content="", tool_calls=[{"name": "vector_search", "args": {"query": "python"}, "id": "call_1"}]),
                            ToolMessage(content="[1, 2]", tool_call_id="call_1", name="vector_search")
                        ]
                    )
                    
                    # Act
                    result_state = await query_agent(state)
                    
                    # Assert
                    assert "query_agent_output" in result_state
                    query_output = result_state["query_agent_output"]
                    assert isinstance(query_output, QueryAgentOutput)
                    assert len(query_output.retrieved_job_postings) == 2
                    assert query_output.retrieved_job_postings[0].title == "Python Developer"
                    assert query_output.retrieved_job_postings[1].title == "Data Scientist"
                    
                    # Verify database was called with correct IDs
                    mock_repo.get_by_ids.assert_called_once_with([1, 2])


@pytest.mark.asyncio
async def test_query_agent_empty_results(mock_llm, mock_tool) -> None:
    """Test that query agent handles empty results correctly."""
    # Mock the final response with empty IDs list
    mock_ai_message = AIMessage(content='{"ids": []}')
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            # Mock database access
            with patch('src.infrastructure.db.postgres_utils.db_manager') as mock_db_manager:
                mock_uow = AsyncMock()
                mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
                mock_uow.__aexit__ = AsyncMock()
                mock_uow.session = Mock()
                mock_db_manager.get_uow = Mock(return_value=mock_uow)
                
                with patch('src.infrastructure.db.repositories.job_posting_repo.JobPostingRepository') as MockRepo:
                    mock_repo = Mock()
                    mock_repo.get_by_ids = AsyncMock(return_value=[])
                    MockRepo.return_value = mock_repo
                    
                    query_agent = QueryAgent(tools=[mock_tool])
                    
                    # Arrange
                    state = AgentState(
                        messages=[
                            HumanMessage(content="Find Golang developer jobs"),
                            ToolMessage(content="[]", tool_call_id="call_1", name="vector_search")
                        ]
                    )
                    
                    # Act
                    result_state = await query_agent(state)
                    
                    # Assert
                    assert "query_agent_output" in result_state
                    query_output = result_state["query_agent_output"]
                    assert isinstance(query_output, QueryAgentOutput)
                    assert len(query_output.retrieved_job_postings) == 0


@pytest.mark.asyncio
async def test_query_agent_invalid_json_response(mock_llm, mock_tool) -> None:
    """Test that query agent raises error for invalid JSON response."""
    # Mock the final response with invalid JSON
    mock_ai_message = AIMessage(content='not valid json')
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            query_agent = QueryAgent(tools=[mock_tool])
            
            # Arrange
            state = AgentState(
                messages=[
                    HumanMessage(content="Find jobs"),
                    ToolMessage(content="[1, 2, 3]", tool_call_id="call_1", name="vector_search")
                ]
            )
            
            # Act & Assert
            with pytest.raises(ValueError, match="QueryAgent output is not valid"):
                await query_agent(state)


@pytest.mark.asyncio
async def test_query_agent_output_structure(mock_llm, mock_tool, sample_job_postings) -> None:
    """Test that query agent returns properly structured output."""
    # Mock the final response
    mock_ai_message = AIMessage(content='{"ids": [1, 2]}')
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            # Mock database access
            with patch('src.infrastructure.db.postgres_utils.db_manager') as mock_db_manager:
                mock_uow = AsyncMock()
                mock_uow.__aenter__ = AsyncMock(return_value=mock_uow)
                mock_uow.__aexit__ = AsyncMock()
                mock_uow.session = Mock()
                mock_db_manager.get_uow = Mock(return_value=mock_uow)
                
                with patch('src.infrastructure.db.repositories.job_posting_repo.JobPostingRepository') as MockRepo:
                    mock_repo = Mock()
                    mock_repo.get_by_ids = AsyncMock(return_value=sample_job_postings)
                    MockRepo.return_value = mock_repo
                    
                    query_agent = QueryAgent(tools=[mock_tool])
                    
                    # Arrange
                    state = AgentState(
                        messages=[
                            HumanMessage(content="Find jobs"),
                            ToolMessage(content="[1, 2]", tool_call_id="call_1", name="vector_search")
                        ]
                    )
                    
                    # Act
                    result_state = await query_agent(state)
                    
                    # Assert
                    assert "query_agent_output" in result_state
                    query_output = result_state["query_agent_output"]
                    assert isinstance(query_output, QueryAgentOutput)
                    assert hasattr(query_output, 'retrieved_job_postings')
                    assert isinstance(query_output.retrieved_job_postings, list)
                    assert all(isinstance(jp, JobPosting) for jp in query_output.retrieved_job_postings)
                    
                    # Verify job posting structure
                    for job_posting in query_output.retrieved_job_postings:
                        assert hasattr(job_posting, 'id')
                        assert hasattr(job_posting, 'title')
                        assert hasattr(job_posting, 'description')
                        assert hasattr(job_posting, 'company')
                        assert hasattr(job_posting, 'salary_min')
                        assert hasattr(job_posting, 'salary_max')
                        assert hasattr(job_posting, 'specializations')

