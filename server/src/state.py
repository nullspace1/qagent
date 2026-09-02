"""Agent state models and immutable-style state updates."""

from typing import Any, cast

from pydantic import BaseModel, Field, field_serializer, field_validator
from pydantic_ai import Agent

from .messages import create_message_adapter
from .messages_base import BaseMessage
from .serializable_tool import (
    BaseSerializableTool,
    SerializableTool,
    create_tool_adapter,
)
from .settings import AgentSettings


def _empty_context() -> list[BaseMessage]:
    return []


def _empty_tools() -> list[SerializableTool]:
    return []


class AgentState(BaseModel):
    """Conversation context and tools available at a point in time."""

    context: list[BaseMessage] = Field(default_factory=_empty_context)
    available_tools: list[SerializableTool] = Field(default_factory=_empty_tools)
    system_prompt: str = Field(default_factory=str)
    instructions: list[str] = Field(default_factory=list)

    @field_validator("context", mode="before")
    @classmethod
    def deserialize_context(cls, context: object) -> object:
        """Restore concrete messages using their computed discriminator."""
        if not isinstance(context, list):
            return context
        adapter = create_message_adapter()
        items = cast(list[object], context)
        return [adapter.validate_python(message) for message in items]

    @field_serializer("context")
    def serialize_context(
        self, context: list[BaseMessage]
    ) -> list[dict[str, Any]]:
        """Serialize every context item using its concrete runtime model."""
        return [message.model_dump(mode="json") for message in context]

    @field_validator("available_tools", mode="before")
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

    @field_serializer("available_tools")
    def serialize_tools(
        self, tools: list[BaseSerializableTool]
    ) -> list[dict[str, Any]]:
        """Serialize every tool using its concrete runtime model."""
        return [tool.model_dump(mode="json") for tool in tools]

    def apply_state(
        self,
        settings: AgentSettings,
        dependencies: BaseModel,
    ) -> Agent[BaseModel, str]:
        """Construct an agent configured from this state snapshot."""
        return Agent(
            name=settings.agent_name,
            description=settings.agent_description,
            retries=settings.tool_retries,
            tool_timeout=settings.tool_timeout,
            model=settings.model_definitions.create_fallback_model(),
            end_strategy=settings.end_strategy,
            deps_type=type(dependencies),
            tools=[tool.to_tool() for tool in self.available_tools],
            instructions=self.instructions,
            system_prompt=self.system_prompt,
            model_settings=settings.model_settings,
        )

    def with_new_context(self, context: list[BaseMessage]) -> "AgentState":
        return self.model_copy(update={"context": context.copy()})
    
    def with_new_tools(self, tools: list[SerializableTool]) -> "AgentState":
        return self.model_copy(update={"available_tools": tools.copy()})
    
    def with_new_system_prompt(self, system_prompt: str) -> "AgentState":
        return self.model_copy(update={"system_prompt": system_prompt})
    
    def with_new_instructions(self, instructions: list[str]) -> "AgentState":
        return self.model_copy(update={"instructions": instructions.copy()})
