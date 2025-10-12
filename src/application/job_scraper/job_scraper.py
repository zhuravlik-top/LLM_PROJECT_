from jobspy import scrape_jobs
from src.domain.entities.db.scrapped_job_posting import ScrappedJobPosting
import time
from typing import List, Any, Dict
import math
import hashlib
class JobScraper:
    def __init__(
        self,
        website_name: str, 
        search_term: str, 
        location: str, 
        results_wanted: int, 
        offset: int = 0, 
        max_retries: int = 3, 
        results_in_each_iteration: int = 30, 
        sleeping_secs: int = 10, 
        linkedin_fetch_description: bool = True,
        is_remote: bool = False,
        hours_old: int = None,
        country_indeed: str = 'USA', 
    ):
        self.website_name = website_name
        self.search_term = search_term
        self.location = location
        self.country_indeed = country_indeed
        self.results_wanted = results_wanted
        self.initial_offset = offset
        self.offset = offset
        self.max_retries = max_retries
        self.results_in_each_iteration = min(results_in_each_iteration, results_wanted)
        self.sleeping_secs = sleeping_secs
        self.linkedin_fetch_description = linkedin_fetch_description
        self.is_remote = is_remote
        self.hours_old = hours_old
        self.retry_count = 0
        self.all_scraped_jobs = []

    def _clean_nan_values(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert NaN values to None for Pydantic compatibility."""
        cleaned = {}
        for key, value in data.items():
            if isinstance(value, float) and math.isnan(value):
                cleaned[key] = None
            elif isinstance(value, list):
                cleaned[key] = [None if isinstance(v, float) and math.isnan(v) else v for v in value]
            else:
                cleaned[key] = value
        return cleaned

    def _generate_fallback_id(self, job_data: Dict[str, Any]) -> str:
        """Generate a fallback ID when the scraped ID is None."""
        # Try to use job_url as the base for ID generation
        if job_data.get('job_url'):
            url = job_data['job_url']
            # Create a hash of the URL to ensure uniqueness
            url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
            site = job_data.get('site', 'unknown')
            return f"{site}-{url_hash}"
        
        # Fallback to hash of multiple fields
        unique_string = (
            f"{job_data.get('site', '')}"
            f"{job_data.get('title', '')}"
            f"{job_data.get('company', '')}"
            f"{job_data.get('location', '')}"
            f"{job_data.get('date_posted', '')}"
        )
        hash_value = hashlib.md5(unique_string.encode()).hexdigest()[:12]
        return f"generated-{hash_value}"

    def _ensure_valid_id(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure the job has a valid ID, generating one if necessary."""
        if job_data.get('id') is None or job_data.get('id') == '':
            job_data['id'] = self._generate_fallback_id(job_data)
        return job_data

    def launch(self) -> List[ScrappedJobPosting]:
        self.all_scraped_jobs = []
        print(', '.join('%s: %s' % item for item in vars(self).items()))
        while len(self.all_scraped_jobs) < self.results_wanted:
            if self.retry_count >= self.max_retries:
                print("Max retries reached. Exiting.")
                break

            scraped_jobs = self.iteration()
            self.all_scraped_jobs.extend(scraped_jobs)

        return self.all_scraped_jobs
    
    def iteration(self) -> List[ScrappedJobPosting]:
        retry_count = 0
        scraped_jobs = []
        while retry_count < self.max_retries:
            print("Doing from", self.offset, "to", self.offset + self.results_in_each_iteration, "jobs")
            try:
                jobs = scrape_jobs(
                    offset=self.offset, 
                    site_name = self.website_name,
                    search_term = self.search_term,
                    location=self.location,
                    is_remote=self.is_remote,
                    hours_old=self.hours_old,
                    results_wanted=min(self.results_in_each_iteration, self.results_wanted - len(self.all_scraped_jobs)), 
                    country_indeed=self.country_indeed,
                    linkedin_fetch_description=self.linkedin_fetch_description
                )
                if len(jobs) == 0:
                    raise Exception("No scraped jobs")
                else:
                    break
            except Exception as e:
                print(f"Error: {e}")
                retry_count += 1
                if retry_count >= self.max_retries:
                    print("Max retries reached. Exiting.")
                    raise Exception("Max retries reached. Exiting.")
                else:
                    print("Sleeping secs before retry", self.sleeping_secs * (retry_count + 1))
                    time.sleep(self.sleeping_secs * (retry_count + 1))

        print(f"Fetched {len(jobs)} jobs")

        scraped_jobs.extend([
            ScrappedJobPosting(**self._ensure_valid_id(self._clean_nan_values(job))) 
            for job in jobs.to_dict('records')
        ])
        self.offset += self.results_in_each_iteration

        print(f"Scraped {len(scraped_jobs)} jobs in this iteration")

        if len(self.all_scraped_jobs) < self.results_wanted:
            print(f"Sleeping {self.sleeping_secs} secs before next iteration")
            time.sleep(self.sleeping_secs)  

        return scraped_jobs

