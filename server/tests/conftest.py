from __future__ import annotations

from collections.abc import Generator, Sequence
import sys
from typing import Any, Literal

import pytest
from pydantic import Field
from pydantic.json_schema import JsonSchemaValue
from pydantic_ai import Tool

from server.src.listeners import BaseEventListener
from server.src.messages import UserMessage
from server.src.messages_base import BaseMessage
from server.src.model_definition import ModelDefinition, ModelDefinitions
from server.src.serializable_tool import BaseSerializableTool
from server.src.session import Session, SessionDependencies
from server.src.settings import AgentSettings, RunSettings


@pytest.fixture(autouse=True)
def restore_import_state() -> Generator[None, None, None]:
    original_path = sys.path.copy()
    original_plugins = {
        name for name in sys.modules if name.startswith("_qagent_plugin_")
    }
    yield
    sys.path[:] = original_path
    for module_name in list(sys.modules):
        if (
            module_name.startswith("_qagent_plugin_")
            and module_name not in original_plugins
        ):
            sys.modules.pop(module_name, None)


class Dependencies(SessionDependencies):
    token: str = "secret"


def echo(value: str = "echo") -> str:
    return value


class SerializableEchoTool(BaseSerializableTool):
    required_context: dict[str, JsonSchemaValue] = Field(default_factory=dict)
    label: str = "echo"

    @property
    def tool_type(self) -> Literal["pytest_echo_tool"]:
        return "pytest_echo_tool"

    def to_tool(self) -> Tool[Any]:
        return Tool(echo)


class EchoListener(BaseEventListener):
    suffix: str = "listener"

    @property
    def listener_type(self) -> Literal["pytest_echo_listener"]:
        return "pytest_echo_listener"

    def on_message(
        self, last_message: BaseMessage, message_history: Sequence[BaseMessage]
    ) -> BaseMessage:
        return UserMessage(user_message=self.suffix)


class FailingListener(BaseEventListener):
    @property
    def listener_type(self) -> Literal["pytest_failing_listener"]:
        return "pytest_failing_listener"

    def on_message(
        self, last_message: BaseMessage, message_history: Sequence[BaseMessage]
    ) -> BaseMessage:
        raise RuntimeError("listener failed")


@pytest.fixture
def dependencies() -> Dependencies:
    return Dependencies()


@pytest.fixture
def agent_settings() -> AgentSettings:
    return AgentSettings(
        agent_name="pytest-agent",
        agent_description="offline test agent",
        model_definitions=ModelDefinitions(
            models=[ModelDefinition(provider="test", name="offline")]
        ),
    )


@pytest.fixture
def run_settings() -> RunSettings:
    return RunSettings(retries=2)


@pytest.fixture
def session(
    dependencies: Dependencies,
    agent_settings: AgentSettings,
    run_settings: RunSettings,
) -> Session:
    return Session(
        dependencies=dependencies,
        agent_settings=agent_settings,
        run_settings=run_settings,
    )
