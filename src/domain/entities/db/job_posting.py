from typing import Optional, List, TYPE_CHECKING, Any
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import Text
from pgvector.sqlalchemy import Vector
import numpy as np
from pydantic import field_serializer
from src.settings.app_settings import settings

class JobPosting(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    url: str
    title: str
    description: str = Field(sa_column=Column(Text))
    company: str
    location: str
    embedding: Optional[List[float]] = Field(
        default=None,
        sa_column=Column(Vector(settings.EMBEDDING_DIMENSION))
    )
    
    @field_serializer('embedding')
    def _serialize_embedding(self, value: Any) -> Optional[List[float]]:
        """Convert numpy array to list for serialization."""
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value