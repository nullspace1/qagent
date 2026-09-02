from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    ModelRequest,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from safe_result import Ok

from server.src.messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    PullingAgentErrorMessage,
    ModelRequestMessage,
    ModelResponseMessage,
    UserMessage,
)
from server.src.model_definition import ModelDefinitions
from server.src.model_message_converter import ModelMessageConverter
from server.src.qagent import QAgent
from server.src.session import Session
from server.src.settings import RunSettings
from server.src.state import AgentState


class ScriptedRun:
    def __init__(self, nodes: list[object], error: Exception | None = None):
        self.nodes = iter(nodes)
        self.error = error

    async def __aenter__(self) -> "ScriptedRun":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def __aiter__(self) -> "ScriptedRun":
        return self

    async def __anext__(self) -> object:
        try:
            return next(self.nodes)
        except StopIteration:
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            raise StopAsyncIteration from None


class ScriptedAgent:
    def __init__(self, nodes: list[object], error: Exception | None = None):
        self.nodes = nodes
        self.error = error
        self.iter_arguments: dict[str, Any] = {}

    def iter(self, **kwargs: Any) -> ScriptedRun:
        self.iter_arguments = kwargs
        return ScriptedRun(self.nodes, self.error)

    @staticmethod
    def is_model_request_node(node: object) -> bool:
        return hasattr(node, "request")

    @staticmethod
    def is_call_tools_node(node: object) -> bool:
        return hasattr(node, "model_response")


class ScriptedSession:
    def __init__(self, agent: ScriptedAgent):
        self.agent = agent
        self.dependencies = object()
        self.messages: list[object] = []
        self.context: list[object] = []
        self.run_settings = RunSettings(retries=3)

    def push_message(self, message: object) -> Ok[None]:
        self.messages.append(message)
        self.context.append(message)
        return Ok(None)

    def pull_state(self) -> Ok[object]:
        return Ok(SimpleNamespace(context=self.context.copy()))

    def pull_agent(self) -> Ok[tuple[ScriptedAgent, object, RunSettings]]:
        return Ok((self.agent, SimpleNamespace(context=self.context.copy()), self.run_settings))


@pytest.mark.asyncio
async def test_send_message_tracks_tool_intermediate_and_final_messages() -> None:
    initial = ModelRequest(parts=[UserPromptPart(content="hello")])
    tool_response = ModelResponse(
        parts=[ToolCallPart(tool_name="echo", args={"value": "hello"}, tool_call_id="1")]
    )
    tool_result_request = ModelRequest(
        parts=[ToolReturnPart(tool_name="echo", content="hello", tool_call_id="1")]
    )
    final_response = ModelResponse(parts=[TextPart(content="done")])
    agent = ScriptedAgent(
        [
            SimpleNamespace(request=initial),
            SimpleNamespace(model_response=tool_response),
            SimpleNamespace(request=tool_result_request),
            SimpleNamespace(model_response=final_response),
        ]
    )
    session = ScriptedSession(agent)

    await QAgent(ModelMessageConverter()).send_message(session, "hello")  # type: ignore[arg-type]

    assert [type(message) for message in session.messages] == [
        UserMessage,
        ModelResponseMessage,
        ModelRequestMessage,
        ModelResponseMessage,
        AgentRunCompletedMessage,
    ]
    assert agent.iter_arguments["deps"] is session.dependencies
    assert agent.iter_arguments["retries"] == 3


@pytest.mark.asyncio
async def test_send_message_records_iteration_exception() -> None:
    agent = ScriptedAgent([], RuntimeError("model failed"))
    session = ScriptedSession(agent)

    await QAgent(ModelMessageConverter()).send_message(session, "hello")  # type: ignore[arg-type]

    assert isinstance(session.messages[-1], AgentRunErrorMessage)
    assert not any(isinstance(item, AgentRunCompletedMessage) for item in session.messages)


@pytest.mark.asyncio
async def test_send_message_records_pulling_agent_error_when_agent_creation_fails(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = RuntimeError("agent creation failed")

    def fail_agent_creation(self: AgentState, *args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(AgentState, "apply_state", fail_agent_creation)

    await QAgent(ModelMessageConverter()).send_message(session, "hello")

    assert isinstance(session.messages[-1], PullingAgentErrorMessage)
    assert session.messages[-1].error.error_type == "RuntimeError"
    assert session.messages[-1].error.message == "agent creation failed"
    assert not any(isinstance(item, AgentRunCompletedMessage) for item in session.messages)


@pytest.mark.asyncio
async def test_fallback_uses_second_local_model(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("first")
        raise ModelAPIError("first", "offline failure")

    def succeed(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("second")
        return ModelResponse(parts=[TextPart(content="fallback succeeded")])

    fallback = FallbackModel(FunctionModel(fail), FunctionModel(succeed))

    def create_fallback(self: ModelDefinitions) -> FallbackModel:
        return fallback

    monkeypatch.setattr(ModelDefinitions, "create_fallback_model", create_fallback)

    await QAgent(ModelMessageConverter()).send_message(session, "hello")

    assert calls == ["first", "second"]
    assert any(isinstance(item, ModelResponseMessage) for item in session.messages)
    assert isinstance(session.messages[-1], AgentRunCompletedMessage)


@pytest.mark.asyncio
async def test_all_fallback_models_failing_records_error(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelAPIError("offline", "failure")

    fallback = FallbackModel(FunctionModel(fail), FunctionModel(fail))

    def create_fallback(self: ModelDefinitions) -> FallbackModel:
        return fallback

    monkeypatch.setattr(ModelDefinitions, "create_fallback_model", create_fallback)

    await QAgent(ModelMessageConverter()).send_message(session, "hello")

    assert isinstance(session.messages[-1], AgentRunErrorMessage)
    assert len(session.messages[-1].causes) == 2
    assert not any(isinstance(item, AgentRunCompletedMessage) for item in session.messages)
