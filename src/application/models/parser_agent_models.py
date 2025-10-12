from pydantic import BaseModel, Field
from src.application.models.base_agent_models import BaseAgentInput, BaseAgentOutput
from enum import Enum
from typing import List

class Specialization(str, Enum):
    DATA_SCIENTIST = "data scientist"
    DATA_ENGINEER = "data engineer"
    DATA_ANALYST = "data analyst"
    FRONTEND_DEVELOPER = "frontend developer"
    JAVA_BACKEND_DEVELOPER = "java backend developer"
    PYTHON_BACKEND_DEVELOPER = "python backend developer"
    NODE_JS_BACKEND_DEVELOPER = "node.js backend developer"
    C_SHARP_BACKEND_DEVELOPER = "c# backend developer"
    C_PLUS_PLUS_BACKEND_DEVELOPER = "c++ backend developer"
    ANDROID_DEVELOPER = "android developer"
    IOS_DEVELOPER = "ios developer"
    OTHER = "other"

class WorkModel(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ON_SITE = "on-site"

class EducationLevel(str, Enum):
    BACHELOR = "bachelor"
    MASTER = "master"
    PHD = "phd"

class WorkModelDescription(BaseModel):
    work_model: WorkModel = Field(description="Work model of the job")
    description: str = Field(description="Description of the work model")

    
class SpecializationScore(BaseModel):
    specialization: Specialization = Field(description="Specialization of the job")
    score: int = Field(description="confidence score for the specialization")
    reason: str = Field(description="reason for the score")

class EducationDescription(BaseModel):
    education_level: EducationLevel = Field(description="Required education level for the job")
    education_field: str = Field(description="Required education field for the job")

class Salary(BaseModel):
    min_salary: int = Field(description="Minimum salary for the job")
    max_salary: int = Field(description="Maximum salary for the job")
    currency: str = Field(description="Currency of the salary")

class Requirements(BaseModel):
    years_of_experience: int = Field(description="Years of experience required for the job")
    education: EducationDescription = Field(description="Required education for the job")
    technical_skills: List[str] = Field(description="Technical skills required for the job")
    soft_skills: List[str] = Field(description="Soft skills required for the job")
    language: str = Field(description="Language required for the job")
    other_requirements: List[str] = Field(description="Other requirements for the job")

class ParserAgentInput(BaseAgentInput):
    pass

class ParserAgentOutput(BaseAgentOutput):
    specializations: List[SpecializationScore] = Field(description="Specializations of the job with confidence scores and reasons")
    salary: Salary = Field(description="Salary of the job")
    benefits: List[str] = Field(description="Benefits of the job")
    responsibilities: List[str] = Field(description="Responsibilities of the job")
    requirements: Requirements = Field(description="Requirements of the job")
    work_model: WorkModelDescription = Field(description="Work model of the job")
