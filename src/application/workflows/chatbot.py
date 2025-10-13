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
        logger.info("[Chatbot] Starting _get_response_from_state")
        logger.info("[Chatbot] State keys: %s", list(state.keys()))
        
        # Check if query was filtered by moderation
        moderation_output = state.get("moderation_output")
        logger.info("[Chatbot] moderation_output exists: %s", moderation_output is not None)
        
        if moderation_output and not moderation_output.is_relevant:
            logger.info("[Chatbot] Query was filtered by moderation: %s", moderation_output.reason)
            return ChatbotResponse(
                answer=f"Irrelevant query. {moderation_output.reason}",
                job_postings=[]
            )
        
        # Get job postings from query agent
        query_agent_output = state.get("query_agent_output")
        logger.info("[Chatbot] query_agent_output exists: %s", query_agent_output is not None)
        
        if not query_agent_output:
            logger.error("[Chatbot] No query_agent_output found in state")
            return ChatbotResponse(
                answer="Failed to process your request.",
                job_postings=[]
            )
        
        logger.info("[Chatbot] Retrieved %d job postings from query agent", 
                   len(query_agent_output.retrieved_job_postings) if query_agent_output.retrieved_job_postings else 0)
        
        # Get formatted answer from writer agent
        writer_agent_output = state.get("writer_agent_output")
        logger.info("[Chatbot] writer_agent_output exists: %s", writer_agent_output is not None)
        
        if not writer_agent_output:
            # Fallback if writer agent didn't run or failed
            logger.warning("[Chatbot] No writer_agent_output found in state - using fallback message")
            logger.warning("[Chatbot] Available state keys: %s", list(state.keys()))
            answer = "Your request was processed successfully, but the response formatting failed."
        else:
            logger.info("[Chatbot] Using formatted answer from writer agent")
            answer = writer_agent_output.formatted_answer
        
        job_postings = query_agent_output.retrieved_job_postings
        logger.info("[Chatbot] Returning response with %d job postings", len(job_postings) if job_postings else 0)
        
        return ChatbotResponse(
            answer=answer,
            job_postings=job_postings
        )

    @observe(name="chatbot.run")
    async def run(self, request: UserRequest) -> ChatbotResponse:
        try:
            logger.info("[Chatbot] Starting chatbot.run for chat_id: %d", request.chat_id)
            logger.info("[Chatbot] User query: %s", request.query)
            
            # Validate chat exists
            await self._validate_chat_exists(request.chat_id)
            logger.info("[Chatbot] Chat validated successfully")
            
            # Load chat history
            chat_history = await self._load_chat_history(request.chat_id)
            logger.info("[Chatbot] Loaded %d messages from chat history", len(chat_history))
            
            # Build state with history and current message
            state = AgentState(messages=self._user_request_to_messages(request, chat_history))
            logger.info("[Chatbot] Initial state created with %d messages", len(state.get("messages", [])))
            
            # Run the graph
            logger.info("[Chatbot] Starting graph execution")
            result_state_dict = await self.graph.ainvoke(
                state,
                config={"configurable": {"thread_id": str(request.chat_id)}},
            )
            logger.info("[Chatbot] Graph execution completed")
            logger.info("[Chatbot] Result state keys: %s", list(result_state_dict.keys()))
            
            # Get response
            response = self._get_response_from_state(result_state_dict)
            logger.info("[Chatbot] Response created with answer length: %d chars", len(response.answer))
            
            # Save messages to database
            await self._save_messages(
                chat_id=request.chat_id,
                user_query=request.query,
                assistant_response=response
            )
            logger.info("[Chatbot] Messages saved to database")
            
            # Update langfuse trace
            self.langfuse_client.update_current_trace(
                input=request.query,
                output=response.answer,
                metadata={
                    "chat_id": request.chat_id,
                    "state": result_state_dict,
                }
            )
            logger.info("[Chatbot] Langfuse trace updated")
            
            logger.info("[Chatbot] Chatbot.run completed successfully")
            return response
        except Exception as e:
            logger.exception("[Chatbot] Chatbot execution failed: %s", str(e))
            raise