"""Conversation session orchestration."""

import datetime
from uuid import uuid4
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator
from pydantic_ai import Agent
from safe_result import Err, Ok, Result

from .exceptions import AgentStateMappingException, ListenerException
from .listeners import (
    BaseEventListener,
    EventListener,
    create_listener_adapter,
)
from .messages import (
    AgentStateMappingErrorMessage,
    GeneralErrorMessage,
    PullingAgentErrorMessage,
    ListenerErrorMessage,
    create_message_adapter,
)
from .messages_base import BaseMessage
from .serializable_tool import (
    BaseSerializableTool,
    SerializableTool,
    create_tool_adapter,
)
from .settings import AgentSettings, RunSettings
from .state import AgentState


def _empty_messages() -> list[BaseMessage]:
    return []


def _empty_tools() -> list[SerializableTool]:
    return []


def _empty_listeners() -> list[EventListener]:
    return []


class SessionDependencies(BaseModel):
    """JSON-backed dependency values preserved across session rehydration."""

    model_config = ConfigDict(extra="allow")

type Turn = Literal["user", "agent"]

class Session(BaseModel):
    """Stores messages, listeners, and incrementally computed state snapshots."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: float = Field(default_factory=lambda: datetime.datetime.now().timestamp())
    tools: list[SerializableTool] = Field(default_factory=_empty_tools)
    messages: list[BaseMessage] = Field(default_factory=_empty_messages)
    listeners: list[EventListener] = Field(default_factory=_empty_listeners)
    dependencies: SessionDependencies
    agent_settings: AgentSettings
    run_settings: RunSettings = Field(default_factory=RunSettings)
    system_prompt : str = Field(default_factory=str)
    agent_state: list[AgentState] = Field(default_factory=lambda: [])
    
    @field_validator("dependencies", mode="before")
    @classmethod
    def normalize_dependencies(cls, dependencies: object) -> object:
        if isinstance(dependencies, BaseModel):
            return dependencies.model_dump()
        return dependencies

    @model_validator(mode="after")
    def initialize_agent_state(self) -> "Session":
        if len(self.agent_state) == 0:
            self.agent_state = [AgentState(system_prompt = self.system_prompt)]
        return self

    def push_message(self, message: BaseMessage) -> Result[None, ListenerException]:
        
        self.messages.append(message)
        for listener in self.listeners:
            try:
                self.messages.append(
                    listener.on_message(
                        last_message=message,
                        message_history=self.messages,
                    )
                )
            except Exception as error:
                self.messages.append(
                    ListenerErrorMessage(event_listener=listener, exception=error)
                )
                return Err(ListenerException(error))
        return Ok(None)

    def pull_agent(
        self,
    ) -> Result[
        tuple[Agent[BaseModel, str], AgentState, RunSettings],
        AgentStateMappingException,
    ]:
        state_result = self.pull_state()
        if isinstance(state_result, Err):
            return Err(state_result.error)

        state = state_result.value
        agent = state.apply_state(
            self.agent_settings,
            self.dependencies,
        )
        return Ok((agent, state, self.run_settings.model_copy(deep=True)))

    def pull_state(self) -> Result[AgentState, AgentStateMappingException]:
        """Apply unprocessed messages and return the latest state snapshot."""
        while len(self.agent_state) <= len(self.messages):
            previous_state = self.agent_state[-1]
            message = self.messages[len(self.agent_state) - 1]
            try:
                new_state = message.map_state(previous_state)
            except Exception as error:
                self.messages.append(
                    AgentStateMappingErrorMessage(
                        exception=error,
                        previous_state=previous_state,
                        message=message,
                    )
                )
                return Err(AgentStateMappingException(error))
            self.agent_state.append(new_state)
        return Ok(self.agent_state[-1])
    
    def branch_session(self) -> "Session":
        """Create a branch with independent session-owned containers."""
        return self.model_copy(
            update={
                "messages": self.messages.copy(),
                "agent_state": self.agent_state.copy(),
                "listeners": self.listeners.copy(),
                "tools": self.tools.copy(),
                "agent_settings": self.agent_settings.model_copy(deep=True),
                "run_settings": self.run_settings.model_copy(deep=True),
            }
        )
    
    def revert(self, steps: int = 1) -> "Session":
        """Return a new session with a truncated history."""
        if steps < 0:
            raise ValueError("steps must be non-negative")
        messages_len = len(self.messages)
        new_index = max(0, messages_len - steps)
        state_count = min(len(self.agent_state), new_index + 1)
        retained_states = self.agent_state[:state_count].copy()
        if not retained_states:
            retained_states = [AgentState()]

        return self.model_copy(
            update={
                "id": str(uuid4()),
                "messages": self.messages[:new_index].copy(),
                "agent_state": retained_states,
                "listeners": self.listeners.copy(),
                "tools": self.tools.copy(),
                "agent_settings": self.agent_settings.model_copy(deep=True),
                "run_settings": self.run_settings.model_copy(deep=True),
                "dependencies": self.dependencies,
            }
        )

    def last_message_index(self) -> int:
        return len(self.messages) - 1
    
    def push_pulling_agent_error_message(self, error: Exception) -> None:
        self.push_message(PullingAgentErrorMessage.from_exception(error))

    def push_general_error_message(self, error: Exception) -> None:
        self.push_message(GeneralErrorMessage.from_exception(error))
        
    def find_message_by_type(self, message_type: type[BaseMessage]) -> list[BaseMessage]:
        """Return all messages of a given type."""
        return [message for message in self.messages if isinstance(message, message_type)]
        
    @field_validator("messages", mode="before")
    @classmethod
    def deserialize_messages(cls, messages: object) -> object:
        """Restore concrete messages using their computed discriminator."""
        if not isinstance(messages, list):
            return messages
        adapter = create_message_adapter()
        items = cast(list[object], messages)
        return [adapter.validate_python(message) for message in items]
    
    @field_serializer("messages")
    def serialize_messages(
        self, messages: list[BaseMessage]
    ) -> list[dict[str, Any]]:
        """Serialize every message using its concrete runtime model."""
        return [message.model_dump(mode="json") for message in messages]

    @field_validator("listeners", mode="before")
    @classmethod
    def deserialize_listeners(cls, listeners: object) -> object:
        """Restore concrete listeners using their discriminator fields."""
        if not isinstance(listeners, list):
            return listeners
        items = cast(list[object], listeners)
        if not any(isinstance(listener, dict) for listener in items):
            return items
        adapter = create_listener_adapter()
        return [
            adapter.validate_python(listener)
            if isinstance(listener, dict)
            else listener
            for listener in items
        ]

    @field_serializer("listeners")
    def serialize_listeners(
        self, listeners: list[BaseEventListener]
    ) -> list[dict[str, Any]]:
        """Serialize every listener using its concrete runtime model."""
        return [listener.model_dump(mode="json") for listener in listeners]

    @field_validator("tools", mode="before")
    @classmethod
    def deserialize_tools(cls, tools: object) -> object:
        """Restore concrete tools using their discriminator fields."""
        if not isinstance(tools, list):
            return tools
        items = cast(list[object], tools)
        if not any(isinstance(tool, dict) for tool in items):
            return items
        adapter = create_tool_adapter()
        return [
            adapter.validate_python(tool) if isinstance(tool, dict) else tool
            for tool in items
        ]

    @field_serializer("tools")
    def serialize_tools(
        self, tools: list[BaseSerializableTool]
    ) -> list[dict[str, Any]]:
        """Serialize every tool using its concrete runtime model."""
        return [tool.model_dump(mode="json") for tool in tools]
    
