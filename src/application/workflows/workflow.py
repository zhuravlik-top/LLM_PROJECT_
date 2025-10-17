import logging
from typing import Callable, Dict, Iterable, List, Tuple

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from src.application.models.agent_state import AgentState
from src.application.agents.sql_agent import SQLAgent
from src.application.agents.job_posting_agent import JobPostingAgent
from src.application.tools.sql_tool import SQLTool
from src.application.agents.moderation_agent import ModerationAgent
from src.application.tools.job_posting_sql_query_tool import HybridSearchTool
from src.settings.app_settings import get_settings
from src.application.llm.llm_factory import get_chat_model, get_embeddings_model
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

logger = logging.getLogger(__name__)

def _needs_tool(state: AgentState) -> bool:
    """Return True if the last AI message in history requests tool calls."""
    messages = state.get("messages") or []
    if not messages:
        return False
    last = messages[-1]
    return isinstance(last, AIMessage) and bool(getattr(last, "tool_calls", None))


def _is_query_relevant(state: AgentState) -> bool:
    """Return True if the query passed moderation (is relevant)."""
    moderation_output = state.get("moderation_output")
    if moderation_output is None:
        logger.warning("Moderation output not found in state, treating as irrelevant")
        return False
    return moderation_output.is_relevant


def get_compiled_graph() -> CompiledStateGraph:
    settings = get_settings()
    
    graph = StateGraph(
        state_schema=AgentState
    )

    tools = [SQLTool()]

    # Add agents
    graph.add_node("moderation_agent", ModerationAgent())
    graph.add_node("sql_agent", JobPostingAgent())

    # # Tool execution node
    graph.add_node("tools", ToolNode(tools=tools))

    # Wiring: START -> moderation -> (relevant?) -> query_agent -> (tools?) -> query_agent (loop until done) -> END
    graph.add_edge(START, "moderation_agent")
    graph.add_conditional_edges(
        "moderation_agent", 
        _is_query_relevant, 
        {True: "sql_agent", False: END}
    )
    graph.add_conditional_edges(
        "sql_agent", 
        _needs_tool, 
        {True: "tools", False: END}
    )
    graph.add_edge("tools", "sql_agent")

    compiled_graph = graph.compile(checkpointer=MemorySaver())
    
    return compiled_graph


