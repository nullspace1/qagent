from typing import Literal

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from qagent.messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    ModelRequestMessage,
    ModelResponseMessage,
    UserMessage,
)
from qagent.messages_base import BaseMessage
from qagent.model_message_converter import ModelMessageConverter


class NonModelMessage(BaseMessage):
    @property
    def message_type(self) -> Literal["pytest_non_model_message"]:
        return "pytest_non_model_message"


def test_each_message_owns_optional_model_conversion() -> None:
    request = ModelRequest(parts=[UserPromptPart(content="request")])
    response = ModelResponse(parts=[TextPart(content="response")])

    assert isinstance(UserMessage(user_message="user").to_model_message(), ModelRequest)
    assert ModelRequestMessage(request=request).to_model_message() is request
    assert ModelResponseMessage(response=response).to_model_message() is response
    assert NonModelMessage().to_model_message() is None


def test_history_commits_completed_turns_and_omits_non_model_events() -> None:
    response = ModelResponse(parts=[TextPart(content="done")])
    converter = ModelMessageConverter()

    history = converter.to_model_history(
        [
            UserMessage(user_message="hello"),
            NonModelMessage(),
            ModelResponseMessage(response=response),
            AgentRunCompletedMessage(),
        ]
    )

    assert len(history) == 2
    assert isinstance(history[0], ModelRequest)
    assert history[1] is response


def test_failed_and_open_turn_policies() -> None:
    converter = ModelMessageConverter()
    failed = [
        UserMessage(user_message="hello"),
        AgentRunErrorMessage.from_exception(RuntimeError("failed")),
    ]

    assert converter.to_model_history(failed) == []
    assert converter.to_model_history(
        [UserMessage(user_message="open")], include_open_turn=False
    ) == []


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


def test_dynamic_adapter_rejects_unknown_discriminator() -> None:
    converter = ModelMessageConverter()
    assert converter.to_model_message(NonModelMessage()) is None

    from qagent.messages import create_message_adapter

    with pytest.raises(Exception):
        create_message_adapter().validate_python({"message_type": "unknown"})
