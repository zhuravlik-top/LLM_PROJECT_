"""Tests for ModerationAgent"""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import HumanMessage, AIMessage
from src.application.agents.moderation_agent import ModerationAgent
from src.application.models.agent_state import AgentState
from src.application.models.moderation_agent_models import ModerationAgentOutput


@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.with_structured_output = Mock(return_value=mock)
    return mock


@pytest.mark.asyncio
async def test_moderation_agent_relevant_query(mock_llm) -> None:
    """Test that moderation agent correctly identifies relevant queries."""
    # Mock the LLM response
    mock_output = ModerationAgentOutput(
        is_relevant=True,
        reason="The query is about finding Python developer jobs in Moscow"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ModerationAgent, '_create_runnable_chain', return_value=mock_chain):
            moderation_agent = ModerationAgent()
            
            # Arrange
            state = AgentState(
                messages=[HumanMessage(content="Найди вакансии Python разработчика в Москве")]
            )
            
            # Act
            result_state = await moderation_agent(state)
            
            # Assert
            assert "moderation_output" in result_state
            moderation_output = result_state["moderation_output"]
            assert isinstance(moderation_output, ModerationAgentOutput)
            assert moderation_output.is_relevant is True
            assert len(moderation_output.reason) > 0


@pytest.mark.asyncio
async def test_moderation_agent_irrelevant_query(mock_llm) -> None:
    """Test that moderation agent correctly identifies irrelevant queries."""
    # Mock the LLM response
    mock_output = ModerationAgentOutput(
        is_relevant=False,
        reason="The query is about weather, not job search"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ModerationAgent, '_create_runnable_chain', return_value=mock_chain):
            moderation_agent = ModerationAgent()
            
            # Arrange
            state = AgentState(
                messages=[HumanMessage(content="Какая сегодня погода?")]
            )
            
            # Act
            result_state = await moderation_agent(state)
            
            # Assert
            assert "moderation_output" in result_state
            moderation_output = result_state["moderation_output"]
            assert isinstance(moderation_output, ModerationAgentOutput)
            assert moderation_output.is_relevant is False
            assert len(moderation_output.reason) > 0


@pytest.mark.asyncio
async def test_moderation_agent_career_advice_query(mock_llm) -> None:
    """Test that moderation agent accepts career-related queries."""
    # Mock the LLM response
    mock_output = ModerationAgentOutput(
        is_relevant=True,
        reason="The query is about career advice related to data scientist skills"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ModerationAgent, '_create_runnable_chain', return_value=mock_chain):
            moderation_agent = ModerationAgent()
            
            # Arrange
            state = AgentState(
                messages=[HumanMessage(content="Какие навыки нужны для работы data scientist?")]
            )
            
            # Act
            result_state = await moderation_agent(state)
            
            # Assert
            assert "moderation_output" in result_state
            moderation_output = result_state["moderation_output"]
            assert isinstance(moderation_output, ModerationAgentOutput)
            assert moderation_output.is_relevant is True


@pytest.mark.asyncio
async def test_moderation_agent_output_structure(mock_llm) -> None:
    """Test that moderation agent returns properly structured output."""
    # Mock the LLM response
    mock_output = ModerationAgentOutput(
        is_relevant=True,
        reason="The query is about Python developer jobs"
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ModerationAgent, '_create_runnable_chain', return_value=mock_chain):
            moderation_agent = ModerationAgent()
            
            # Arrange
            state = AgentState(
                messages=[HumanMessage(content="Python разработчик")]
            )
            
            # Act
            result_state = await moderation_agent(state)
            
            # Assert
            # With structured output, the result is stored directly in moderation_output
            # and not added to messages history
            assert "moderation_output" in result_state
            moderation_output = result_state["moderation_output"]
            assert isinstance(moderation_output, ModerationAgentOutput)
            assert isinstance(moderation_output.is_relevant, bool)
            assert isinstance(moderation_output.reason, str)
            assert len(moderation_output.reason) > 0

