from typing import Optional
from sqlmodel import SQLModel, Field
from datetime import datetime


class Chat(SQLModel, table=True):
    """Chat session entity."""
    
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

