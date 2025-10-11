from typing import Optional, List, TYPE_CHECKING
from sqlmodel import SQLModel, Field

class JobPostingRaw(SQLModel):
    id: Optional[int] = Field(default=None, primary_key=True)
    url: str
    title: str
    description: str
    company: str
    location: str
