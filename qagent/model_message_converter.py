"""Conversion between conversation messages and Pydantic AI model history."""

from collections.abc import Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
)

from .messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    ModelRequestMessage,
    ModelResponseMessage,
    UserMessage,
)
from .messages_base import BaseMessage


class ModelMessageConverter:
    """Convert canonical model messages in both directions."""

    def to_message(
        self, message: ModelRequest | ModelResponse
    ) -> ModelRequestMessage | ModelResponseMessage:
        """Wrap one Pydantic AI model message for the conversation log."""
        if isinstance(message, ModelRequest):
            return ModelRequestMessage(request=message)
        return ModelResponseMessage(response=message)

    def to_model_message(self, message: BaseMessage) -> ModelMessage | None:
        """Convert one relevant conversation message into model history."""
        return message.to_model_message()

    def to_model_history(
        self,
        context: Sequence[BaseMessage],
        *,
        include_open_turn: bool = True,
    ) -> list[ModelMessage]:
        """Build validated history from completed turns and the latest open turn."""
        history: list[ModelMessage] = []
        current_turn: list[ModelMessage] | None = None

        for message in context:
            if isinstance(message, UserMessage):
                current_turn = []
            elif isinstance(message, AgentRunCompletedMessage):
                if current_turn is not None:
                    history.extend(current_turn)
                    current_turn = None
                continue
            elif isinstance(message, AgentRunErrorMessage):
                current_turn = None
                continue

            if current_turn is not None:
                model_message = message.to_model_message()
                if model_message is not None:
                    current_turn.append(model_message)

        if include_open_turn and current_turn is not None:
            history.extend(current_turn)

        return ModelMessagesTypeAdapter.validate_python(history)
