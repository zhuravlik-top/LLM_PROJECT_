import logging
from typing import Callable, Dict, Iterable, List, Tuple

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from src.application.models.agent_state import AgentState
from src.application.agents.query_agent import QueryAgent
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


def get_compiled_graph() -> CompiledStateGraph:
    settings = get_settings()
    
    graph = StateGraph(
        state_schema=AgentState
    )

    tools = [JobPostingVectorSearchTool()]

    graph.add_node("query_agent", QueryAgent(tools=tools))

    # Tool execution node
    graph.add_node("tools", ToolNode(tools=tools))

    # Wiring with conditional routing for tool use
    graph.add_edge(START, "query_agent")
    graph.add_conditional_edges("query_agent", _needs_tool, {True: "tools", False: END})
    graph.add_edge("tools", "query_agent")

    compiled_graph = graph.compile(checkpointer=MemorySaver())
    
    return compiled_graph


