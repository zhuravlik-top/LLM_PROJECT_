from typing import Any, List, Optional, TypedDict, NotRequired, Annotated
from pydantic import BaseModel
from langchain_core.messages import BaseMessage
from src.application.models.query_agent_models import QueryAgentOutput
from src.application.models.moderation_agent_models import ModerationAgentOutput
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Состояние графа, разделяемое между всеми агентами"""
    messages: NotRequired[Annotated[List[BaseMessage], add_messages]]
    moderation_output: NotRequired[ModerationAgentOutput]
    query_agent_output: NotRequired[QueryAgentOutput]