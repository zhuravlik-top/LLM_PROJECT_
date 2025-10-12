from typing import Optional, List, TYPE_CHECKING, Any
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import Text, JSON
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
    location_city: Optional[str] = None
    location_state: Optional[str] = None
    location_country: Optional[str] = None
    embedding: Optional[List[float]] = Field(
        default=None,
        sa_column=Column(Vector(settings.EMBEDDING_DIMENSION))
    )
    # Parsed fields
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    primary_specialization: Optional[str] = None
    specializations: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    benefits: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    responsibilities: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    requirements_years_of_experience: Optional[int] = None
    requirements_education_level: Optional[str] = None
    requirements_education_field: Optional[str] = None
    requirements_technical: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    requirements_soft: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    requirements_other: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    requirements_language: Optional[str] = None
    work_model: Optional[str] = None
    work_model_description: Optional[str] = None
    
    @field_serializer('embedding')
    def _serialize_embedding(self, value: Any) -> Optional[List[float]]:
        """Convert numpy array to list for serialization."""
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value