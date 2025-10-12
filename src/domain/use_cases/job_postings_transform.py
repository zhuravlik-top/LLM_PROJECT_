from typing import List
from src.domain.entities.db.job_posting import JobPosting
from src.domain.entities.internal.job_posting_response import JobPostingResponse
import logging
logger = logging.getLogger(__name__)

def transform_job_postings(job_postings: List[JobPosting]) -> List[JobPostingResponse]:
    return [
        JobPostingResponse(
            id=job_posting.id,
            url=job_posting.url,
            title=job_posting.title, 
            description=job_posting.description, 
            company=job_posting.company, 
            location_city=job_posting.location_city,
            location_state=job_posting.location_state,
            location_country=job_posting.location_country,
            salary_min=job_posting.salary_min,
            salary_max=job_posting.salary_max,
            salary_currency=job_posting.salary_currency,
            primary_specialization=job_posting.primary_specialization,
            specializations=job_posting.specializations,
            benefits=job_posting.benefits,
            responsibilities=job_posting.responsibilities,
            requirements_years_of_experience=job_posting.requirements_years_of_experience,
            requirements_education_level=job_posting.requirements_education_level,
            requirements_education_field=job_posting.requirements_education_field,
            requirements_technical=job_posting.requirements_technical,
            requirements_soft=job_posting.requirements_soft,
            requirements_other=job_posting.requirements_other,
            requirements_language=job_posting.requirements_language,
            work_model=job_posting.work_model,
            work_model_description=job_posting.work_model_description
        ) 
        for job_posting in job_postings
    ]