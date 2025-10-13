"""Writer Agent for formatting final responses to users."""

import logging
from src.application.models.agent_state import AgentState
from src.application.agents.base_agent import BaseAgent
from src.application.models.writer_agent_models import WriterAgentOutput

logger = logging.getLogger(__name__)


class WriterAgent(BaseAgent):
    """Agent that formats the final response with retrieved job postings."""
    
    def __init__(self):
        super().__init__(
            name="writer_agent",
            structured_output_model=WriterAgentOutput
        )
    
    def _prepare_input(self, state: AgentState) -> AgentState:
        """Prepare input for the writer agent with query agent results."""
        logger.info("[WriterAgent] Starting _prepare_input")
        
        # Get the query agent output with job postings
        query_agent_output = state.get("query_agent_output")
        logger.info("[WriterAgent] query_agent_output exists: %s", query_agent_output is not None)
        
        if query_agent_output:
            job_postings = query_agent_output.retrieved_job_postings
            logger.info("[WriterAgent] Number of retrieved job postings: %d", len(job_postings) if job_postings else 0)
        
        if query_agent_output and query_agent_output.retrieved_job_postings:
            try:
                # Add job postings as context for the writer agent
                from langchain_core.messages import HumanMessage
                import json
                
                job_postings = query_agent_output.retrieved_job_postings
                logger.info("[WriterAgent] Processing %d job postings for context", len(job_postings))
                
                # Convert job postings to a JSON string for the context
                # Exclude embedding and description to reduce context size
                job_postings_data = [jp.model_dump(exclude={'embedding', 'description'}) for jp in job_postings]
                job_postings_json = json.dumps(job_postings_data, indent=2, ensure_ascii=False)
                logger.info("[WriterAgent] Job postings JSON length: %d chars", len(job_postings_json))
                
                messages = state.get("messages", [])
                logger.info("[WriterAgent] Current message count: %d", len(messages) if messages else 0)
                
                context_message = HumanMessage(
                    content=f"\n\n--- Retrieved Job Postings ---\n{job_postings_json}"
                )
                messages.append(context_message)
                state["messages"] = messages
                logger.info("[WriterAgent] Added job postings context message")
            except Exception as e:
                logger.exception("[WriterAgent] Error preparing job postings context: %s", str(e))
                raise
        else:
            logger.warning("[WriterAgent] No job postings to add to context")
        
        logger.info("[WriterAgent] _prepare_input completed successfully")
        return state
    
    async def _handle_output(self, result: WriterAgentOutput, state: AgentState) -> AgentState:
        """Store the formatted answer."""
        logger.info("[WriterAgent] Starting _handle_output")
        logger.info("[WriterAgent] Result type: %s", type(result))
        
        if isinstance(result, WriterAgentOutput):
            logger.info("[WriterAgent] Generated formatted response (%d chars)", len(result.formatted_answer))
            logger.debug("[WriterAgent] First 200 chars of response: %s", result.formatted_answer[:200])
            state["writer_agent_output"] = result
            logger.info("[WriterAgent] Successfully stored writer_agent_output in state")
        else:
            logger.error("[WriterAgent] Result is not WriterAgentOutput type, got: %s", type(result))
        
        logger.info("[WriterAgent] _handle_output completed")
        return state

