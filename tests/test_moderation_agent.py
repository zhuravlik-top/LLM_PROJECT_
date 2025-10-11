"""Tests for ModerationAgent"""

import pytest
from langchain_core.messages import HumanMessage, AIMessage
from src.application.agents.moderation_agent import ModerationAgent
from src.application.models.agent_state import AgentState
from src.application.models.moderation_agent_models import ModerationAgentOutput


@pytest.fixture
def moderation_agent() -> ModerationAgent:
    """Create a moderation agent instance for testing."""
    return ModerationAgent()


@pytest.mark.asyncio
async def test_moderation_agent_relevant_query(moderation_agent: ModerationAgent) -> None:
    """Test that moderation agent correctly identifies relevant queries."""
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
async def test_moderation_agent_irrelevant_query(moderation_agent: ModerationAgent) -> None:
    """Test that moderation agent correctly identifies irrelevant queries."""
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
async def test_moderation_agent_career_advice_query(moderation_agent: ModerationAgent) -> None:
    """Test that moderation agent accepts career-related queries."""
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
async def test_moderation_agent_output_structure(moderation_agent: ModerationAgent) -> None:
    """Test that moderation agent returns properly structured output."""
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

