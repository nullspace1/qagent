
"""Validated model configuration and fallback-model construction."""

from pydantic import BaseModel, Field, field_validator
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel


class ModelDefinition(BaseModel):
    """Provider and provider-specific name for one language model."""

    provider: str = Field(min_length=1)
    name: str = Field(min_length=1)

    @field_validator("provider", "name")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @property
    def model_id(self) -> str:
        """Return the identifier format understood by Pydantic AI."""
        return f"{self.provider}:{self.name}"

    def create_model(self) -> Model:
        """Instantiate this model using Pydantic AI's provider registry."""
        return infer_model(self.model_id)


class ModelDefinitions(BaseModel):
    """An ordered model list where later entries act as fallbacks."""

    models: list[ModelDefinition] = Field(min_length=1)

    def create_fallback_model(self) -> FallbackModel:
        models = [definition.create_model() for definition in self.models]
        return FallbackModel(models[0], *models[1:])
