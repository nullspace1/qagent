from typing import Literal

from pydantic import BaseModel, ConfigDict


class Dependencies(BaseModel):
    """Arbitrary JSON dependencies supplied when creating a session."""

    model_config = ConfigDict(extra="allow")


class MessageRequest(BaseModel):
    
    message: str

type SessionState = Literal["running", "waiting", "error", "none"]    

class SessionStatus(BaseModel):
    
    session_id: str
    state: SessionState
