from pydantic import BaseModel

class JobPostingResponse(BaseModel):
    id: int
    title: str
    description: str
    company: str
    location: str