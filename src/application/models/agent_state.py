from typing import Any, List, Optional, TypedDict, NotRequired, Annotated
from pydantic import BaseModel
from langchain_core.messages import BaseMessage
from src.application.models.query_agent_models import QueryAgentOutput
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Состояние графа, разделяемое между всеми агентами"""
    messages: NotRequired[Annotated[List[BaseMessage], add_messages]]
    query_agent_output: NotRequired[QueryAgentOutput]