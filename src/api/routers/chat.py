"""Router for chat management endpoints."""

from typing import Any
import logging
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.infrastructure.db.postgres_utils import DatabaseManager
from src.infrastructure.db.repositories.chat_repo import ChatRepository
from src.domain.entities.db.chat import Chat

router = APIRouter(prefix="/chats", tags=["chats"])
logger = logging.getLogger(__name__)


class CreateChatResponse(BaseModel):
    """Response model for creating a new chat."""
    chat_id: int


async def get_db_manager() -> DatabaseManager:
    """Dependency to get database manager from app state."""
    from src.api.main import app
    return app.state.db


@router.post("", response_model=CreateChatResponse)
async def create_chat(db_manager: DatabaseManager = Depends(get_db_manager)) -> CreateChatResponse:
    """Create a new chat session."""
    try:
        async with db_manager.get_uow() as uow:
            chat_repo = ChatRepository(uow.session)
            chat = Chat()
            chat = await chat_repo.upsert(chat)
            await uow.commit()
            return CreateChatResponse(chat_id=chat.id)
    except Exception as exc:
        logger.exception("Failed to create chat: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

