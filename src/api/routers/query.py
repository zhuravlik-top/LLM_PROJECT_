from typing import Any, List
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.application.models.agent_state import AgentState
from src.application.workflows.workflow import get_compiled_graph
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from src.domain.entities.internal.chatbot_response import ChatbotResponse
from src.domain.entities.internal.user_request import UserRequest
from src.application.workflows.chatbot import Chatbot
from src.infrastructure.db.postgres_utils import DatabaseManager

router = APIRouter(prefix="/query", tags=["query"])
logger = logging.getLogger(__name__)


async def get_db_manager() -> DatabaseManager:
    """Dependency to get database manager from app state."""
    from src.api.main import app
    return app.state.db


@router.post("", response_model=ChatbotResponse)
async def query_endpoint(
    user_request: UserRequest,
    graph=Depends(get_compiled_graph),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    try:
        chatbot = Chatbot(graph, db_manager)
        response = await chatbot.run(user_request)
        return response
    
    except ValueError as exc:
        # Handle validation errors (e.g., chat not found)
        error_msg = str(exc)
        if "not found" in error_msg:
            logger.warning("Chat not found: %s", error_msg)
            raise HTTPException(status_code=404, detail=error_msg)
        raise HTTPException(status_code=400, detail=error_msg)
    
    except Exception as exc:
        # Log full stacktrace for easier debugging, then return a clean HTTP error
        logger.exception("Query endpoint failed: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


