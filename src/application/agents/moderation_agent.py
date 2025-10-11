"""Moderation Agent for filtering irrelevant queries."""

import logging
from src.application.models.agent_state import AgentState
from src.application.agents.base_agent import BaseAgent
from src.application.models.moderation_agent_models import ModerationAgentOutput

logger = logging.getLogger(__name__)


class ModerationAgent(BaseAgent):
    """Agent that filters out irrelevant queries before processing."""
    
    def __init__(self):
        super().__init__(
            name="moderation_agent",
            structured_output_model=ModerationAgentOutput
        )
    
    def _prepare_input(self, state: AgentState) -> AgentState:
        """Prepare input for the moderation agent."""
        return state
    
    async def _handle_output(self, result: ModerationAgentOutput, state: AgentState) -> AgentState:
        """Store the moderation result."""
        logger.info(
            "Query is %s. Reason: %s", 
            "RELEVANT" if result.is_relevant else "IRRELEVANT",
            result.reason
        )
        
        state["moderation_output"] = result
        return state

