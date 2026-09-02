"""Conversion between conversation messages and Pydantic AI model history."""

from collections.abc import Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
)

from .messages import ModelRequestMessage, ModelResponseMessage
from .messages_base import BaseMessage


class ModelMessageConverter:
    """Convert canonical model messages in both directions."""

    def to_message(
        self, message: ModelRequest | ModelResponse
    ) -> ModelRequestMessage | ModelResponseMessage:
        """Wrap one Pydantic AI model message for the conversation log."""
        if isinstance(message, ModelRequest):
            return ModelRequestMessage(request=message)
        return ModelResponseMessage(pydantic_message=message)

    def to_model_message(self, message: BaseMessage) -> ModelMessage | None:
        """Convert one relevant conversation message into model history."""
        return message.to_model_message()

    def to_model_history(
        self,
        context: Sequence[BaseMessage],
    ) -> list[ModelMessage]:
        """Convert the model-relevant messages in an already-mapped context."""
        history = [
            model_message
            for message in context
            if (model_message := message.to_model_message()) is not None
        ]
        return ModelMessagesTypeAdapter.validate_python(history)
