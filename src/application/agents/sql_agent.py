from src.application.agents.base_agent import BaseAgent
from src.application.llm.llm_factory import get_chat_model
from src.application.tools.sql_tool import SQLTool
from src.application.models.agent_state import AgentState
from src.infrastructure.db.postgres_utils import db_manager
from src.application.models.sql_agent_models import SQLAgentOutput
from langchain_core.messages import AIMessage
import logging

logger = logging.getLogger(__name__)

class SQLAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="sql_agent",
            llm=get_chat_model("sql_agent"),
            tools=[SQLTool()],
            prompt_variables=["db_schema"]
        )

    async def _aprepare_input(self, state: AgentState) -> AgentState:
        schema = await db_manager.get_db_schema()
        state["db_schema"] = schema.model_dump()
        logger.info(f"Prepared input. DB schema: {state['db_schema']}")
        return state

    async def _handle_output(self, result: AIMessage, state: AgentState) -> AgentState:
        logger.info(f"SQL Agent handling output. Result content: {result.content}")
        
        # Check if there are any tool messages in the state
        messages = state.get("messages", [])
        tool_messages = [msg for msg in messages if hasattr(msg, 'name') and msg.name == "sql_tool"]
        logger.info(f"Found {len(tool_messages)} sql_tool messages in state")
        
        for i, msg in enumerate(tool_messages):
            logger.info(f"Tool message {i}: name={getattr(msg, 'name', 'N/A')}, content={getattr(msg, 'content', 'N/A')[:200]}...")
        
        returned_rows = self._extract_data_from_tool(state, "sql_tool")
        logger.info(f"Extracted returned_rows: {returned_rows}")
        
        state["sql_agent_output"] = SQLAgentOutput(result=result.content, returned_rows=returned_rows)
        return state