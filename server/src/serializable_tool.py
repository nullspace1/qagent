

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, TypeAdapter, computed_field, create_model
from pydantic.json_schema import JsonSchemaValue
from pydantic_ai import Tool

from .polymorphic_adapter import create_dynamic_adapter, literal_property_tag

class BaseSerializableTool(BaseModel, ABC):
    """JSON-safe configuration capable of constructing a runtime tool."""

    required_context: dict[str, JsonSchemaValue]

    @computed_field  # type: ignore[prop-decorator]
    @property
    @abstractmethod
    def tool_type(self) -> str:
        """Return the stable tool discriminator."""
        raise NotImplementedError

    def required_context_model(self) -> type[BaseModel]:
        fields: dict[str, Any] = {key: (Any, ...) for key in self.required_context}
        return create_model(self.tool_type + "RequiredContext", **fields)

    @abstractmethod
    def to_tool(self) -> Tool[Any]:
        """Construct the runtime Pydantic AI tool."""
        raise NotImplementedError


class SkillTool(BaseSerializableTool):
    name: str
    description: str
    prompt: str

    def to_tool(self) -> Tool[Any]:
        return Tool(lambda: self.prompt, name=self.name, description=self.description)

    @computed_field
    @property
    def tool_type(self) -> Literal["skill"]:
        return "skill"


type SerializableTool = BaseSerializableTool


def _tool_tag(tool_type: type[BaseSerializableTool]) -> str:
    return literal_property_tag(tool_type, "tool_type")


def create_tool_adapter() -> TypeAdapter[BaseSerializableTool]:
    """Build an adapter from every concrete serializable tool imported so far."""
    return create_dynamic_adapter(
        BaseSerializableTool,
        "tool_type",
        _tool_tag,
    )
