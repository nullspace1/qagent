from pydantic import BaseModel, ConfigDict


class Dependencies(BaseModel):
    """Arbitrary JSON dependencies supplied when creating a session."""

    model_config = ConfigDict(extra="allow")


class MessageRequest(BaseModel):
    
    message: str
    
    
class SessionStatus(BaseModel):
    
    session_id: str
    state: str
