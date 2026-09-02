from typing import Literal

import pytest
from pydantic_ai.models.test import TestModel
from safe_result import Err, Ok

from server.src.exceptions import AgentStateMappingException, ListenerException
from server.src.messages import (
    AgentStateMappingErrorMessage,
    ListenerErrorMessage,
    UserMessage,
)
from server.src.messages_base import BaseMessage
from server.src.model_definition import ModelDefinitions
from server.src.session import Session
from server.src.state import AgentState

from server.tests.conftest import EchoListener, FailingListener, SerializableEchoTool
from server.tests.conftest import Dependencies
from server.src.settings import AgentSettings, RunSettings


class FailingMappingMessage(BaseMessage):
    @property
    def message_type(self) -> Literal["pytest_failing_mapping_message"]:
        return "pytest_failing_mapping_message"

    def map_state(self, state: AgentState) -> AgentState:
        raise RuntimeError("mapping failed")


def test_session_does_not_validate_tool_context_schema(
    dependencies: Dependencies,
    agent_settings: AgentSettings,
    run_settings: RunSettings,
) -> None:
    tool = SerializableEchoTool(
        required_context={"missing": {"type": "integer"}}
    )

    created = Session(
        dependencies=dependencies,
        agent_settings=agent_settings,
        run_settings=run_settings,
        tools=[tool],
    )

    assert created.tools == [tool]


def test_push_message_runs_listeners_in_order(session: Session) -> None:
    session.listeners = [EchoListener(suffix="first"), EchoListener(suffix="second")]
    original = UserMessage(user_message="original")

    result = session.push_message(original)

    assert isinstance(result, Ok)
    assert [message.user_message for message in session.messages if isinstance(message, UserMessage)] == [
        "original",
        "first",
        "second",
    ]


def test_listener_exception_is_recorded_and_stops_processing(session: Session) -> None:
    session.listeners = [FailingListener(), EchoListener(suffix="not-called")]

    result = session.push_message(UserMessage(user_message="original"))

    assert isinstance(result, Err)
    assert isinstance(result.error, ListenerException)
    assert len(session.messages) == 2
    assert isinstance(session.messages[-1], ListenerErrorMessage)


def test_pull_state_processes_pending_messages_once(session: Session) -> None:
    first = UserMessage(user_message="first")
    second = UserMessage(user_message="second")
    session.messages.extend([first, second])

    result = session.pull_state()
    repeated = session.pull_state()

    assert isinstance(result, Ok)
    assert isinstance(repeated, Ok)
    assert result.value.context == [first, second]
    assert repeated.value is result.value
    assert len(session.agent_state) == 3


def test_pull_state_records_mapping_failure(session: Session) -> None:
    failing = FailingMappingMessage()
    session.messages.append(failing)

    result = session.pull_state()

    assert isinstance(result, Err)
    assert isinstance(result.error, AgentStateMappingException)
    assert isinstance(session.messages[-1], AgentStateMappingErrorMessage)
    assert session.messages[-1].message is failing


def test_pull_agent_uses_latest_state_and_copies_run_settings(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    def create_test_model(self: ModelDefinitions) -> TestModel:
        return TestModel(custom_output_text="offline")

    monkeypatch.setattr(ModelDefinitions, "create_fallback_model", create_test_model)
    session.messages.append(UserMessage(user_message="hello"))

    result = session.pull_agent()

    assert isinstance(result, Ok)
    _, state, returned_run_settings = result.value
    assert state.context == session.messages
    assert returned_run_settings == session.run_settings
    assert returned_run_settings is not session.run_settings


def test_branch_has_independent_session_containers(session: Session) -> None:
    session.messages.append(UserMessage(user_message="source"))
    session.listeners.append(EchoListener())
    session.tools.append(SerializableEchoTool())
    branch = session.branch_session()

    branch.messages.append(UserMessage(user_message="branch"))
    branch.agent_state.append(AgentState())
    branch.listeners.clear()
    branch.tools.clear()
    branch.agent_settings.agent_name = "branch"
    branch.run_settings.retries = 99

    assert len(session.messages) == 1
    assert len(session.agent_state) == 1
    assert len(session.listeners) == 1
    assert len(session.tools) == 1
    assert session.agent_settings.agent_name != "branch"
    assert session.run_settings.retries != 99


@pytest.mark.parametrize("steps", [2, 20])
def test_revert_handles_normal_and_excessive_steps(session: Session, steps: int) -> None:
    session.messages.extend(
        [UserMessage(user_message=str(index)) for index in range(3)]
    )
    original_id = session.id

    reverted = session.revert(steps)

    assert reverted.id != original_id
    assert len(reverted.messages) == max(0, 3 - steps)
    assert len(reverted.agent_state) >= 1
    reverted.messages.append(UserMessage(user_message="independent"))
    assert len(session.messages) == 3


def test_revert_partially_processed_history_can_pull_to_latest(session: Session) -> None:
    messages = [UserMessage(user_message=str(index)) for index in range(3)]
    session.messages.extend(messages)
    assert isinstance(session.pull_state(), Ok)
    session.messages.append(UserMessage(user_message="pending"))

    reverted = session.revert(1)
    result = reverted.pull_state()

    assert isinstance(result, Ok)
    assert result.value.context == messages


def test_revert_rejects_negative_steps(session: Session) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        session.revert(-1)


def test_last_message_index(session: Session) -> None:
    assert session.last_message_index() == -1
    session.messages.extend([UserMessage(user_message="one"), UserMessage(user_message="two")])
    assert session.last_message_index() == 1


def test_session_round_trip_restores_tools_and_listeners(session: Session) -> None:
    session.tools = [SerializableEchoTool(label="round-trip")]
    session.listeners = [EchoListener(suffix="round-trip")]
    session.messages = [UserMessage(user_message="hello")]

    restored = Session.model_validate_json(session.model_dump_json())

    assert isinstance(restored.tools[0], SerializableEchoTool)
    assert isinstance(restored.listeners[0], EchoListener)
    assert isinstance(restored.messages[0], UserMessage)
