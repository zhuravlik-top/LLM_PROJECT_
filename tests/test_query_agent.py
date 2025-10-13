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
async def test_query_agent_final_answer_formatted(mock_llm, mock_tool) -> None:
    """Test that query agent correctly generates formatted answer."""
    # Mock the final response from LLM with formatted answer
    formatted_response = """I found 2 job postings that match your search.

## 1. Python Developer at ACME Corp
- Location: Berlin, Germany
- Salary: 3000-5000 USD

## 2. Data Scientist at Tech Inc
- Location: Warsaw, Poland
- Salary: 4000-6000 EUR"""
    
    mock_ai_message = AIMessage(content=formatted_response)
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            query_agent = QueryAgent(tools=[mock_tool])
            
            # Arrange - state after tool execution
            state = AgentState(
                messages=[
                    HumanMessage(content="Find Python developer jobs"),
                    AIMessage(content="", tool_calls=[{"name": "vector_search", "args": {"query": "python"}, "id": "call_1"}]),
                    ToolMessage(content='[{"id": 1, "title": "Python Developer"}, {"id": 2, "title": "Data Scientist"}]', tool_call_id="call_1", name="vector_search")
                ]
            )
            
            # Act
            result_state = await query_agent(state)
            
            # Assert
            assert "query_agent_output" in result_state
            query_output = result_state["query_agent_output"]
            assert isinstance(query_output, QueryAgentOutput)
            assert hasattr(query_output, 'formatted_answer')
            assert query_output.formatted_answer == formatted_response
            assert "Python Developer" in query_output.formatted_answer
            assert "Data Scientist" in query_output.formatted_answer


@pytest.mark.asyncio
async def test_query_agent_empty_results(mock_llm, mock_tool) -> None:
    """Test that query agent handles empty results correctly."""
    # Mock the final response with a message about no results
    mock_ai_message = AIMessage(content="I couldn't find any Golang developer jobs matching your criteria. Try broadening your search or checking back later.")
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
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
            assert hasattr(query_output, 'formatted_answer')
            assert "couldn't find" in query_output.formatted_answer.lower() or "no" in query_output.formatted_answer.lower()


@pytest.mark.asyncio
async def test_query_agent_direct_response_without_tool(mock_llm, mock_tool) -> None:
    """Test that query agent can respond directly without calling tools."""
    # Mock a response to a general question that doesn't require tool usage
    mock_ai_message = AIMessage(content="A data scientist is a professional who uses statistical analysis and machine learning to extract insights from data.")
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            query_agent = QueryAgent(tools=[mock_tool])
            
            # Arrange - No tool messages, direct response
            state = AgentState(
                messages=[
                    HumanMessage(content="What is a data scientist?")
                ]
            )
            
            # Act
            result_state = await query_agent(state)
            
            # Assert
            assert "query_agent_output" in result_state
            query_output = result_state["query_agent_output"]
            assert isinstance(query_output, QueryAgentOutput)
            assert hasattr(query_output, 'formatted_answer')
            assert "data scientist" in query_output.formatted_answer.lower()
            assert len(query_output.formatted_answer) > 0


@pytest.mark.asyncio
async def test_query_agent_output_structure(mock_llm, mock_tool) -> None:
    """Test that query agent returns properly structured output."""
    # Mock the final response with formatted answer
    formatted_answer = "I found 2 job postings for you."
    mock_ai_message = AIMessage(content=formatted_answer)
    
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
                    ToolMessage(content='[{"id": 1, "title": "Python Developer"}, {"id": 2, "title": "Data Scientist"}]', tool_call_id="call_1", name="vector_search")
                ]
            )
            
            # Act
            result_state = await query_agent(state)
            
            # Assert
            assert "query_agent_output" in result_state
            query_output = result_state["query_agent_output"]
            assert isinstance(query_output, QueryAgentOutput)
            assert hasattr(query_output, 'formatted_answer')
            assert isinstance(query_output.formatted_answer, str)
            assert len(query_output.formatted_answer) > 0


@pytest.mark.asyncio
async def test_query_agent_followup_without_tool_call(mock_llm, mock_tool) -> None:
    """Test that query agent doesn't call tool for follow-up questions about existing results."""
    # Mock response that filters from existing tool results
    filtered_response = "I found 2 positions that require Docker:\n\n### 1. Senior Backend Developer\n- Skills: Python, Docker, Kubernetes"
    mock_ai_message = AIMessage(content=filtered_response)
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_ai_message)
        
        with patch.object(QueryAgent, '_create_runnable_chain', return_value=mock_chain):
            query_agent = QueryAgent(tools=[mock_tool])
            
            # Arrange - state with previous tool results and follow-up question
            job_postings_json = '[{"id": 1, "title": "Senior Backend Developer", "requirements_technical": ["Python", "Docker", "Kubernetes"]}, {"id": 2, "title": "Backend Engineer", "requirements_technical": ["Python", "Docker", "Redis"]}, {"id": 3, "title": "Full Stack Developer", "requirements_technical": ["Python", "React", "PostgreSQL"]}]'
            
            state = AgentState(
                messages=[
                    HumanMessage(content="Find data science jobs"),
                    AIMessage(content="", tool_calls=[{"name": "vector_search", "args": {"query": "data science"}, "id": "call_1"}]),
                    ToolMessage(content=job_postings_json, tool_call_id="call_1", name="vector_search"),
                    AIMessage(content="I found 3 positions..."),
                    HumanMessage(content="Which of those require Docker?")  # Follow-up question
                ]
            )
            
            # Act
            result_state = await query_agent(state)
            
            # Assert - should respond without tool call
            assert "query_agent_output" in result_state
            query_output = result_state["query_agent_output"]
            assert isinstance(query_output, QueryAgentOutput)
            assert "Docker" in query_output.formatted_answer
            
            # Verify no tool call was made (check the last message isn't requesting tools)
            last_message = result_state["messages"][-1]
            assert isinstance(last_message, AIMessage)
            assert not hasattr(last_message, 'tool_calls') or len(getattr(last_message, 'tool_calls', [])) == 0

