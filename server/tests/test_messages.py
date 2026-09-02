from typing import Literal

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from server.src.messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    GeneralErrorMessage,
    ModelRequestMessage,
    ModelResponseMessage,
    PullingAgentErrorMessage,
    UserMessage,
    create_message_adapter,
)
from server.src.messages_base import BaseMessage
from server.src.model_message_converter import ModelMessageConverter


class NonModelMessage(BaseMessage):
    @property
    def message_type(self) -> Literal["pytest_non_model_message"]:
        return "pytest_non_model_message"


def test_each_message_owns_optional_model_conversion() -> None:
    request = ModelRequest(parts=[UserPromptPart(content="request")])
    response = ModelResponse(parts=[TextPart(content="response")])

    assert isinstance(UserMessage(user_message="user").to_model_message(), ModelRequest)
    assert ModelRequestMessage(request=request).to_model_message() is request
    message = ModelResponseMessage(pydantic_message=response)
    assert message.to_model_message() is response
    assert message.response == "response"
    serialized = message.model_dump(mode="json")
    assert serialized["response"] == "response"
    assert serialized["pydantic_message"]["parts"][0]["content"] == "response"
    assert NonModelMessage().to_model_message() is None


def test_history_converts_context_and_omits_non_model_events() -> None:
    response = ModelResponse(parts=[TextPart(content="done")])
    converter = ModelMessageConverter()

    history = converter.to_model_history(
        [
            UserMessage(user_message="hello"),
            NonModelMessage(),
            ModelResponseMessage(pydantic_message=response),
            AgentRunCompletedMessage(),
        ]
    )

    assert len(history) == 2
    assert isinstance(history[0], ModelRequest)
    assert history[1] is response


def test_history_includes_open_user_message() -> None:
    history = ModelMessageConverter().to_model_history(
        [UserMessage(user_message="open")]
    )

    assert len(history) == 1
    assert isinstance(history[0], ModelRequest)


def test_exception_groups_are_flattened() -> None:
    error = ExceptionGroup(
        "outer",
        [RuntimeError("one"), ExceptionGroup("inner", [ValueError("two")])],
    )

    message = AgentRunErrorMessage.from_exception(error)

    assert [(item.error_type, item.message) for item in message.causes] == [
        ("RuntimeError", "one"),
        ("ValueError", "two"),
    ]


@pytest.mark.parametrize(
    "message_type",
    [GeneralErrorMessage, PullingAgentErrorMessage],
)
def test_error_messages_round_trip_through_json(message_type: type[BaseMessage]) -> None:
    message = message_type.from_exception(RuntimeError("known failure"))  # type: ignore[attr-defined]

    serialized = message.model_dump_json()
    restored = create_message_adapter().validate_json(serialized)

    assert type(restored) is message_type
    assert restored.model_dump(mode="json") == message.model_dump(mode="json")
    assert restored.model_dump(mode="json")["error"] == {
        "error_type": "RuntimeError",
        "message": "known failure",
    }


def test_dynamic_adapter_rejects_unknown_discriminator() -> None:
    converter = ModelMessageConverter()
    assert converter.to_model_message(NonModelMessage()) is None

    with pytest.raises(Exception):
        create_message_adapter().validate_python({"message_type": "unknown"})
