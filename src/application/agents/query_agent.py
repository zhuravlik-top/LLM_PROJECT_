"""Query Agent for answering user questions about job postings."""

import logging
from typing import List
from langchain.tools import BaseTool
from src.application.models.agent_state import AgentState
from src.application.agents.base_agent import BaseAgent
from src.application.models.query_agent_models import QueryAgentOutput
from src.settings.app_settings import get_settings

logger = logging.getLogger(__name__)


class QueryAgent(BaseAgent):
    """Agent that answers user queries about job postings and formats responses."""
    def __init__(self, tools: List[BaseTool]):
        super().__init__(
            name="query_agent",
            tools=tools
        )
    
    def _prepare_input(self, state: AgentState):
        return state
    
    async def _handle_output(self, result, state: AgentState) -> AgentState:
        """Handle agent output - either tool calls or final formatted response."""
        # If the result contains tool calls, the agent is not done yet
        # Return state as-is and let the workflow execute the tools
        if self._is_tool_call_message(result):
            logger.info("QueryAgent requested %s tool call(s)", len(result.tool_calls))
            return state

        # Check if the last tool execution resulted in an error
        self._check_for_tool_errors(state)

        # Now we have the final answer - store it as the formatted response
        logger.info("QueryAgent generated final response (%d chars)", len(result.content))
        logger.debug("Response preview: %s", result.content[:200])
        
        # Store the formatted answer in the state
        formatted_result = QueryAgentOutput(formatted_answer=result.content)
        state["query_agent_output"] = formatted_result
        
        return state