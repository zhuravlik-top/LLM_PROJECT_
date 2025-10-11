from typing import List
from src.domain.entities.db.job_posting import JobPosting
from src.domain.entities.internal.job_posting_response import JobPostingResponse
import logging
logger = logging.getLogger(__name__)

def transform_job_postings(job_postings: List[JobPosting]) -> List[JobPostingResponse]:
    return [
        JobPostingResponse(
            id=job_posting.id, 
            title=job_posting.title, 
            description=job_posting.description, 
            company=job_posting.company, 
            location=job_posting.location
        ) 
        for job_posting in job_postings
    ]