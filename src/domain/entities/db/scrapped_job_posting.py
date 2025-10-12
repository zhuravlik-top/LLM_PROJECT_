from datetime import datetime
from typing import Optional, List

from sqlmodel import SQLModel, Field, Column
from sqlalchemy import Text, JSON


class ScrappedJobPosting(SQLModel, table=True):
    id: str = Field(default=None, primary_key=True)
    site: str = Field(default=None, sa_column=Column(Text))
    job_url: Optional[str] = None
    job_url_direct: Optional[str] = None
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    date_posted: Optional[datetime] = None
    job_type: Optional[str] = None
    salary_source: Optional[str] = None
    interval: Optional[str] = None
    min_amount: Optional[float] = None
    max_amount: Optional[float] = None
    currency: Optional[str] = None
    is_remote: Optional[bool] = None
    job_level: Optional[str] = None
    job_function: Optional[str] = None
    listing_type: Optional[str] = None
    emails: Optional[str] = None
    description: Optional[str] = Field(default=None, sa_column=Column(Text))
    company_industry: Optional[str] = None
    company_url: Optional[str] = None
    company_logo: Optional[str] = None
    company_url_direct: Optional[str] = None
    company_addresses: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    company_num_employees: Optional[str] = None
    company_revenue: Optional[str] = None
    company_description: Optional[str] = Field(default=None, sa_column=Column(Text))
    skills: Optional[List[str]] = Field(default=None, sa_column=Column(JSON))
    experience_range: Optional[str] = None
    company_rating: Optional[float] = None
    company_reviews_count: Optional[int] = None
    vacancy_count: Optional[int] = None
    work_from_home_type: Optional[str] = None
    is_processed: bool = Field(default=False)
