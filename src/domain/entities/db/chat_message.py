from typing import Optional, Dict, Any
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import Text, JSON
from datetime import datetime


class ChatMessage(SQLModel, table=True):
    """Chat message entity."""
    
    id: Optional[int] = Field(default=None, primary_key=True)
    chat_id: int = Field(foreign_key="chat.id", index=True)
    role: str  # 'user' or 'assistant'
    content: str = Field(sa_column=Column(Text))
    response_data: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=datetime.now)

