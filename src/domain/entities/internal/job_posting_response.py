from typing import Optional, List
from pydantic import BaseModel, computed_field

class JobPostingResponse(BaseModel):
    id: int
    url: str
    title: str
    description: str
    company: str
    location_city: Optional[str] = None
    location_state: Optional[str] = None
    location_country: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    primary_specialization: Optional[str] = None
    specializations: Optional[List[str]] = None
    benefits: Optional[List[str]] = None
    responsibilities: Optional[List[str]] = None
    requirements_years_of_experience: Optional[int] = None
    requirements_education_level: Optional[str] = None
    requirements_education_field: Optional[str] = None
    requirements_technical: Optional[List[str]] = None
    requirements_soft: Optional[List[str]] = None
    requirements_other: Optional[List[str]] = None
    requirements_language: Optional[str] = None
    work_model: Optional[str] = None
    work_model_description: Optional[str] = None
    
    @computed_field
    @property
    def location(self) -> str:
        """Formatted location string from components."""
        parts = [p for p in [self.location_city, self.location_state, self.location_country] if p]
        return ", ".join(parts) if parts else ""