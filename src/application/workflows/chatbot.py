from typing import List
import logging
from datetime import datetime
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from src.domain.entities.internal.user_request import UserRequest
from src.domain.entities.internal.chatbot_response import ChatbotResponse
from src.application.models.agent_state import AgentState
from uuid import uuid4
from src.infrastructure.langfuse.langfuse_utils import get_langfuse_client
from langfuse import observe
from src.domain.use_cases.job_postings_transform import transform_job_postings
from src.infrastructure.db.postgres_utils import DatabaseManager
from src.infrastructure.db.repositories.chat_repo import ChatRepository
from src.infrastructure.db.repositories.chat_message_repo import ChatMessageRepository
from src.domain.entities.db.chat_message import ChatMessage

logger = logging.getLogger(__name__)


class Chatbot:
    def __init__(self, graph: CompiledStateGraph, db_manager: DatabaseManager):
        self.graph = graph
        self.db_manager = db_manager
        self.langfuse_client = get_langfuse_client()

    async def _validate_chat_exists(self, chat_id: int) -> None:
        """Validate that the chat exists in the database."""
        async with self.db_manager.get_uow() as uow:
            chat_repo = ChatRepository(uow.session)
            chat = await chat_repo.get_by_id(chat_id)
            if not chat:
                raise ValueError(f"Chat with id {chat_id} not found")
    
    async def _load_chat_history(self, chat_id: int) -> List[BaseMessage]:
        """Load chat history from database and convert to LangChain messages."""
        async with self.db_manager.get_uow() as uow:
            message_repo = ChatMessageRepository(uow.session)
            messages = await message_repo.get_messages_by_chat_id(chat_id)
            
            langchain_messages: List[BaseMessage] = []
            for msg in messages:
                if msg.role == "user":
                    langchain_messages.append(HumanMessage(content=msg.content))
                elif msg.role == "assistant":
                    langchain_messages.append(AIMessage(content=msg.content))
            
            return langchain_messages
    
    async def _save_messages(self, chat_id: int, user_query: str, assistant_response: ChatbotResponse) -> None:
        """Save user query and assistant response to the database."""
        async with self.db_manager.get_uow() as uow:
            message_repo = ChatMessageRepository(uow.session)
            chat_repo = ChatRepository(uow.session)
            
            # Add user message and assistant response with full response data
            message_entities = [
                ChatMessage(
                    chat_id=chat_id, 
                    role="user", 
                    content=user_query,
                    response_data=None
                ),
                ChatMessage(
                    chat_id=chat_id, 
                    role="assistant", 
                    content=assistant_response.answer,
                    response_data={"job_postings": [jp.model_dump() for jp in assistant_response.job_postings]}
                )
            ]
            await message_repo.upsert(message_entities)
            
            # Update chat timestamp
            chat = await chat_repo.get_by_id(chat_id)
            if chat:
                chat.updated_at = datetime.now()
                await chat_repo.upsert(chat, unique_fields=['created_at'])
            
            await uow.commit()
    
    def _user_request_to_messages(self, request: UserRequest, history: List[BaseMessage]) -> List[BaseMessage]:
        """Combine chat history with current user request."""
        return history + [HumanMessage(content=request.query)]

    def _get_response_from_state(self, state: AgentState) -> ChatbotResponse:
        # Check if query was filtered by moderation
        moderation_output = state.get("moderation_output")
        if moderation_output and not moderation_output.is_relevant:
            return ChatbotResponse(
                answer=f"Irrelevant query. {moderation_output.reason}",
                job_postings=[]
            )
        
        # Get job postings from query agent
        query_agent_output = state.get("query_agent_output")
        if not query_agent_output:
            return ChatbotResponse(
                answer="Failed to process your request.",
                job_postings=[]
            )
        
        job_postings = query_agent_output.retrieved_job_postings
        job_postings_response = transform_job_postings(job_postings)
        return ChatbotResponse(
            answer="Your request was processed successfully.",
            job_postings=job_postings_response
        )

    @observe(name="chatbot.run")
    async def run(self, request: UserRequest) -> ChatbotResponse:
        try:
            # Validate chat exists
            await self._validate_chat_exists(request.chat_id)
            
            # Load chat history
            chat_history = await self._load_chat_history(request.chat_id)
            
            # Build state with history and current message
            state = AgentState(messages=self._user_request_to_messages(request, chat_history))
            
            # Run the graph
            result_state_dict = await self.graph.ainvoke(
                state,
                config={"configurable": {"thread_id": str(request.chat_id)}},
            )
            
            # Get response
            response = self._get_response_from_state(result_state_dict)
            
            # Save messages to database
            await self._save_messages(
                chat_id=request.chat_id,
                user_query=request.query,
                assistant_response=response
            )
            
            # Update langfuse trace
            self.langfuse_client.update_current_trace(
                input=request.query,
                output=response.answer,
                metadata={
                    "chat_id": request.chat_id,
                    "state": result_state_dict,
                }
            )
            
            return response
        except Exception as e:
            logger.exception("Chatbot execution failed: %s", str(e))
            raise