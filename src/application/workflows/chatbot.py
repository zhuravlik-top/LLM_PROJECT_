from typing import List
import logging
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from src.domain.entities.internal.user_request import UserRequest
from src.domain.entities.internal.chatbot_response import ChatbotResponse
from src.application.models.agent_state import AgentState
from langchain_core.messages import AIMessage
from uuid import uuid4
from src.infrastructure.langfuse.langfuse_utils import get_langfuse_client
from langfuse import observe
from src.domain.use_cases.job_postings_transform import transform_job_postings
logger = logging.getLogger(__name__)

class Chatbot:
    def __init__(self, graph: CompiledStateGraph):
        self.graph = graph
        self.langfuse_client = get_langfuse_client()

    def _user_request_to_messages(self, request: UserRequest) -> List[BaseMessage]:
        return [HumanMessage(content=request.query)]

    def _get_response_from_state(self, state: AgentState) -> ChatbotResponse:
        job_postings = state.get("query_agent_output", {}).retrieved_job_postings
        job_postings_response = transform_job_postings(job_postings)
        return ChatbotResponse(answer=job_postings_response)

    @observe(name="chatbot.run")
    async def run(self, request: UserRequest) -> ChatbotResponse:
        request_id = str(uuid4())
        state = AgentState(messages=self._user_request_to_messages(request))
        result_state_dict = await self.graph.ainvoke(
            state,
            config={"configurable": {"thread_id": request_id}},
        )
        response = self._get_response_from_state(result_state_dict)
        self.langfuse_client.update_current_trace(
            input=request.query,
            output=response.answer,
            metadata={
                "state": result_state_dict,
            }
        )
        return response