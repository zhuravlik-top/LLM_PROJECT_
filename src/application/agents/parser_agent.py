"""Parser Agent for extracting structured information from job postings."""

import logging
from src.application.models.agent_state import AgentState
from src.application.agents.base_agent import BaseAgent
from src.application.models.parser_agent_models import ParserAgentOutput

logger = logging.getLogger(__name__)


class ParserAgent(BaseAgent):
    """Agent that parses job posting text and extracts structured information."""
    
    def __init__(self):
        super().__init__(
            name="parser_agent",
            structured_output_model=ParserAgentOutput
        )
    
    def _prepare_input(self, state: AgentState) -> AgentState:
        """Prepare input for the parser agent."""
        return state
    
    async def _handle_output(self, result: ParserAgentOutput, state: AgentState) -> AgentState:
        """Store the parser result."""
        logger.info(
            "Job posting parsed successfully. Specializations: %s, Salary: %s-%s %s",
            [spec.specialization.value for spec in result.specializations],
            result.salary.min_salary,
            result.salary.max_salary,
            result.salary.currency
        )
        
        state["parser_output"] = result
        return state


