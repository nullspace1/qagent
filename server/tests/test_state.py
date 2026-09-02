import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from pydantic_ai.messages import ModelResponse, TextPart

from server.src.messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    GeneralErrorMessage,
    ModelResponseMessage,
    PullingAgentErrorMessage,
    TurnErrorMessage,
    UserMessage,
)
from server.src.messages_base import BaseMessage
from server.src.model_definition import ModelDefinitions
from server.src.serializable_tool import SerializableTool
from server.src.settings import AgentSettings
from server.src.state import AgentState

from server.tests.conftest import Dependencies, SerializableEchoTool


def test_empty_state_has_independent_defaults() -> None:
    first = AgentState()
    second = AgentState()

    assert first.context == []
    assert first.available_tools == []
    assert first.system_prompt == ""
    assert first.instructions == []
    first.context.append(UserMessage(user_message="changed"))
    assert second.context == []


def test_context_round_trip_preserves_discriminated_types() -> None:
    state = AgentState(
        context=[
            UserMessage(user_message="hello"),
            AgentRunCompletedMessage(),
        ]
    )

    restored = AgentState.model_validate_json(state.model_dump_json())

    assert isinstance(restored.context[0], UserMessage)
    assert isinstance(restored.context[1], AgentRunCompletedMessage)
    assert restored.context[0].user_message == "hello"


def test_completed_run_keeps_accumulated_turn_without_adding_marker() -> None:
    user = UserMessage(user_message="hello")
    response = ModelResponseMessage(
        pydantic_message=ModelResponse(parts=[TextPart(content="done")])
    )
    state = response.map_state(user.map_state(AgentState()))

    completed = AgentRunCompletedMessage().map_state(state)

    assert completed is state
    assert completed.context == [user, response]


def test_failed_run_removes_latest_user_turn() -> None:
    old_user = UserMessage(user_message="old")
    old_response = ModelResponseMessage(
        pydantic_message=ModelResponse(parts=[TextPart(content="old response")])
    )
    current_user = UserMessage(user_message="current")
    partial_response = ModelResponseMessage(
        pydantic_message=ModelResponse(parts=[TextPart(content="partial")])
    )
    state = AgentState(
        context=[old_user, old_response, current_user, partial_response]
    )

    failed = AgentRunErrorMessage.from_exception(RuntimeError("failed")).map_state(state)

    assert failed.context == [old_user, old_response]
    assert state.context == [old_user, old_response, current_user, partial_response]


@pytest.mark.parametrize(
    "failure",
    [
        GeneralErrorMessage.from_exception(RuntimeError("general failure")),
        PullingAgentErrorMessage.from_exception(RuntimeError("pull failure")),
    ],
)
def test_new_error_messages_remove_latest_user_turn(failure: BaseMessage) -> None:
    old_user = UserMessage(user_message="old")
    old_response = ModelResponseMessage(
        pydantic_message=ModelResponse(parts=[TextPart(content="old response")])
    )
    current_user = UserMessage(user_message="current")
    partial_response = ModelResponseMessage(
        pydantic_message=ModelResponse(parts=[TextPart(content="partial")])
    )
    state = AgentState(
        context=[old_user, old_response, current_user, partial_response]
    )

    assert isinstance(failure, TurnErrorMessage)
    mapped = failure.map_state(state)

    assert mapped.context == [old_user, old_response]
    assert state.context == [old_user, old_response, current_user, partial_response]


def test_tool_round_trip_preserves_concrete_type() -> None:
    state = AgentState(available_tools=[SerializableEchoTool(label="configured")])

    restored = AgentState.model_validate_json(state.model_dump_json())

    assert isinstance(restored.available_tools[0], SerializableEchoTool)
    assert restored.available_tools[0].label == "configured"


def test_apply_state_builds_agent_without_external_provider(
    monkeypatch: pytest.MonkeyPatch,
    agent_settings: AgentSettings,
) -> None:
    def create_test_model(self: ModelDefinitions) -> TestModel:
        return TestModel(custom_output_text="offline")

    monkeypatch.setattr(ModelDefinitions, "create_fallback_model", create_test_model)
    state = AgentState(
        available_tools=[SerializableEchoTool()],
        system_prompt="system",
        instructions=["instruction"],
    )

    agent = state.apply_state(agent_settings, Dependencies())

    assert isinstance(agent, Agent)


def test_update_methods_are_immutable_style() -> None:
    original = AgentState(
        context=[UserMessage(user_message="old")],
        available_tools=[SerializableEchoTool(label="old")],
        system_prompt="old system",
        instructions=["old instruction"],
    )
    new_context: list[BaseMessage] = [UserMessage(user_message="new")]
    new_tools: list[SerializableTool] = [SerializableEchoTool(label="new")]

    context_state = original.with_new_context(new_context)
    tool_state = original.with_new_tools(new_tools)
    prompt_state = original.with_new_system_prompt("new system")
    instruction_state = original.with_new_instructions(["new instruction"])

    assert context_state.context == new_context
    assert tool_state.available_tools == new_tools
    assert prompt_state.system_prompt == "new system"
    assert instruction_state.instructions == ["new instruction"]
    assert isinstance(original.context[0], UserMessage)
    assert original.context[0].user_message == "old"
    assert isinstance(original.available_tools[0], SerializableEchoTool)
    assert original.available_tools[0].label == "old"
    assert original.system_prompt == "old system"
    assert original.instructions == ["old instruction"]
    assert context_state.context is not new_context
    assert tool_state.available_tools is not new_tools
    assert instruction_state.instructions != original.instructions
