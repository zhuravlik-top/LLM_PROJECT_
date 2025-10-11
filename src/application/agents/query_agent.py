"""Query Agent for answering user questions about job postings."""

import logging
from typing import List
from langchain.tools import BaseTool
from pydantic import ValidationError
from json import JSONDecodeError
from src.application.models.agent_state import AgentState
from src.application.agents.base_agent import BaseAgent
from src.application.models.query_agent_models import QueryAgentOutput, QueryAgentOutputIds
from src.domain.entities.db.job_posting import JobPosting
from src.settings.app_settings import get_settings

logger = logging.getLogger(__name__)


class QueryAgent(BaseAgent):
    """Agent that answers user queries about job postings using vector search."""
    def __init__(self, tools: List[BaseTool]):
        

        super().__init__(
            name="query_agent",
            tools=tools
        )
    
    
    def _prepare_input(self, state: AgentState):
        return state
    
    async def _handle_output(self, result, state: AgentState) -> AgentState:
        logger.info("QueryAgent output: %s", result.content)

        # If the result contains tool calls, the agent is not done yet
        # Return state as-is and let the workflow execute the tools
        if self._is_tool_call_message(result):
            logger.info("QueryAgent requested %s tool call(s)", len(result.tool_calls))
            return state

        # Now we have the final answer, parse it
        try:
            job_postings_ids = QueryAgentOutputIds.model_validate_json(result.content)
            logger.info("Job postings IDs: %s", job_postings_ids.ids)
            job_postings = await self._get_job_postings_by_ids(job_postings_ids.ids, state)
            logger.info("Retrieved %s job postings", len(job_postings))
            formatted_result = QueryAgentOutput(retrieved_job_postings=job_postings)
        except (ValidationError, JSONDecodeError) as e:
            logger.error("QueryAgent output is not valid: %s", e)
            raise ValueError(f"QueryAgent output is not valid: {e}")

        state["query_agent_output"] = formatted_result
        return state

    async def _get_job_postings_by_ids(self, ids: List[str], state: AgentState) -> List[JobPosting]:
        """Retrieve full job postings from database by their IDs."""
        from src.infrastructure.db.postgres_utils import db_manager
        from src.infrastructure.db.repositories.job_posting_repo import JobPostingRepository
        
        # Convert string IDs to integers (database expects int IDs)
        int_ids = [int(id_str) for id_str in ids]
        
        async with db_manager.get_uow() as uow:
            repo = JobPostingRepository(uow.session)  # type: ignore[arg-type]
            job_postings = await repo.get_by_ids(int_ids)
        
        return job_postings