"""Core message type, kept dependency-light to avoid circular imports."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field
from pydantic_ai.messages import ModelMessage

if TYPE_CHECKING:
    from .state import AgentState


class BaseMessage(BaseModel):
    """A timestamped event that can transform an agent state."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    id: str = Field(default_factory=lambda: str(uuid4()))
    
    @computed_field 
    @property
    def message_type(self) -> str:
        """Return the stable discriminator used for persistence."""
        raise NotImplementedError

    def map_state(self, state: AgentState) -> AgentState:
        """Append this message to a copied agent-state context."""
        return state.model_copy(update={"context": [*state.context, self]})

    def to_model_message(self) -> ModelMessage | None:
        """Return this event's model-history representation, if it has one."""
        return None
