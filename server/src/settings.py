

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import AgentRetries, ModelSettings, UsageLimits

from .model_definition import ModelDefinitions


def _default_model_settings() -> ModelSettings:
    return {}


class RunSettingsKwargs(TypedDict):
    """Keyword arguments shared by Pydantic AI run methods."""

    model_settings: ModelSettings | None
    usage_limits: UsageLimits
    retries: int | AgentRetries | None
    metadata: dict[str, Any] | None
    infer_name: bool


class AgentSettings(BaseModel):
    """Identity, model selection, and options used to construct an agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_name: str
    agent_description: str
    model_definitions: ModelDefinitions
    tool_timeout: int = Field(default=10)
    tool_retries: int = Field(default=3)
    end_strategy: Literal["early", "graceful", "exhaustive"] = Field(
        default="graceful"
    )
    model_settings: ModelSettings = Field(default_factory=_default_model_settings)



class RunSettings(BaseModel):
    """Serializable options applied to an individual agent run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_settings: ModelSettings | None = None
    usage_limits: UsageLimits = Field(default_factory=UsageLimits)
    retries: int | AgentRetries | None = None
    metadata: dict[str, Any] | None = None
    infer_name: bool = True

    def as_kwargs(self) -> RunSettingsKwargs:
        """Return keyword arguments accepted by Pydantic AI run methods."""
        return {
            "model_settings": self.model_settings,
            "usage_limits": self.usage_limits,
            "retries": self.retries,
            "metadata": self.metadata,
            "infer_name": self.infer_name,
        }


# Backward-compatible public name.
Settings = AgentSettings
