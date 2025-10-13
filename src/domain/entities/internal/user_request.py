from pydantic import BaseModel, Field

class UserRequest(BaseModel):
    chat_id: int = Field(..., description="Chat session ID")
    query: str = Field(..., min_length=1)