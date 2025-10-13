import logging
from typing import Callable, Dict, Iterable, List, Tuple

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from src.application.models.agent_state import AgentState
from src.application.agents.query_agent import QueryAgent
from src.application.agents.moderation_agent import ModerationAgent
from src.application.agents.writer_agent import WriterAgent
from src.application.tools.job_posting_vector_search_tool import JobPostingVectorSearchTool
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

    tools = [JobPostingVectorSearchTool()]

    # Add agents
    graph.add_node("moderation_agent", ModerationAgent())
    graph.add_node("query_agent", QueryAgent(tools=tools))
    graph.add_node("writer_agent", WriterAgent())

    # Tool execution node
    graph.add_node("tools", ToolNode(tools=tools))

    # Wiring: START -> moderation -> (relevant?) -> query_agent -> (tools?) -> writer_agent -> END
    graph.add_edge(START, "moderation_agent")
    graph.add_conditional_edges(
        "moderation_agent", 
        _is_query_relevant, 
        {True: "query_agent", False: END}
    )
    graph.add_conditional_edges(
        "query_agent", 
        _needs_tool, 
        {True: "tools", False: "writer_agent"}
    )
    graph.add_edge("tools", "query_agent")
    graph.add_edge("writer_agent", END)

    compiled_graph = graph.compile(checkpointer=MemorySaver())
    
    return compiled_graph


