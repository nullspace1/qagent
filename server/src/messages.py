"""Serializable conversation message models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart


from .listeners import BaseEventListener
from .messages_base import BaseMessage
from .polymorphic_adapter import create_dynamic_adapter, literal_property_tag

if TYPE_CHECKING:
    from .state import AgentState



class UserMessage(BaseMessage):
    """A prompt submitted by the user."""

    user_message: str

    @property
    def message_type(self) -> Literal["user_message"]:
        return "user_message"

    def to_model_message(self) -> ModelRequest:
        return ModelRequest(parts=[UserPromptPart(content=self.user_message)])


class ModelRequestMessage(BaseMessage):
    """A complete request sent to a model during an agent run."""

    request: ModelRequest

    @property
    def message_type(self) -> Literal["model_request_message"]:
        return "model_request_message"

    def to_model_message(self) -> ModelRequest:
        return self.request


class ModelResponseMessage(BaseMessage):
    """A complete response returned by a model during an agent run."""

    pydantic_message: ModelResponse
    response: str = ""

    @model_validator(mode="after")
    def populate_response(self) -> ModelResponseMessage:
        """Keep a directly serializable copy of all response text."""
        self.response = "".join(
            part.content
            for part in self.pydantic_message.parts
            if isinstance(part, TextPart)
        )
        return self

    @property
    def message_type(self) -> Literal["model_response_message"]:
        return "model_response_message"

    def to_model_message(self) -> ModelResponse:
        return self.pydantic_message


class AgentRunCompletedMessage(BaseMessage):
    """Marks a turn whose model history may be reused by later runs."""

    @property
    def message_type(self) -> Literal["agent_run_completed_message"]:
        return "agent_run_completed_message"

    def map_state(self, state: AgentState) -> AgentState:
        """Commit the current turn by leaving its accumulated context intact."""
        return state


class ErrorDetails(BaseModel):
    """JSON-safe details for one exception in an error chain or group."""

    error_type: str
    message: str

    @classmethod
    def from_exception(cls, error: BaseException) -> ErrorDetails:
        return cls(error_type=type(error).__name__, message=str(error))


class TurnErrorMessage(BaseMessage):
    """Base for errors that discard the latest user turn from model context."""

    def map_state(self, state: AgentState) -> AgentState:
        for index in range(len(state.context) - 1, -1, -1):
            if isinstance(state.context[index], UserMessage):
                return state.with_new_context(state.context[:index])
        return state

class ForgetLastMessage(TurnErrorMessage):
    """Marks a turn that discards the last response so its prompt can be resent."""

    @property
    def message_type(self) -> Literal["forget_last_message"]:
        return "forget_last_message"

    def map_state(self, state: AgentState) -> AgentState:
        """Keep the latest user prompt while discarding its prior response."""
        for index in range(len(state.context) - 1, -1, -1):
            if isinstance(state.context[index], UserMessage):
                return state.with_new_context(state.context[: index + 1])
        return state

class AgentRunErrorMessage(TurnErrorMessage):
    """Marks a failed turn without persisting live exception objects."""

    error: ErrorDetails
    causes: list[ErrorDetails]

    @property
    def message_type(self) -> Literal["agent_run_error_message"]:
        return "agent_run_error_message"

    @classmethod
    def from_exception(cls, error: Exception) -> AgentRunErrorMessage:
        """Create a JSON-safe error record, flattening exception groups."""

        def details(exception: BaseException) -> ErrorDetails:
            return ErrorDetails.from_exception(exception)

        def flatten(exception: BaseException) -> list[ErrorDetails]:
            if isinstance(exception, BaseExceptionGroup):
                exception_group = cast(
                    BaseExceptionGroup[BaseException], exception
                )
                return [
                    item
                    for nested_exception in exception_group.exceptions
                    for item in flatten(nested_exception)
                ]
            return [details(exception)]

        return cls(error=details(error), causes=flatten(error))


class ListenerErrorMessage(BaseMessage):
    """Records an exception raised by a listener."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    event_listener: BaseEventListener
    exception: Exception

    @property
    def message_type(self) -> Literal["listener_error_message"]:
        return "listener_error_message"
    
class GeneralErrorMessage(TurnErrorMessage):
    """Records a JSON-safe summary of an unexpected application error."""

    error: ErrorDetails

    @property
    def message_type(self) -> Literal["general_error_message"]:
        return "general_error_message"

    @classmethod
    def from_exception(cls, error: BaseException) -> GeneralErrorMessage:
        return cls(error=ErrorDetails.from_exception(error))


class PullingAgentErrorMessage(TurnErrorMessage):
    """Records an exception raised while constructing the session agent."""

    error: ErrorDetails

    @property
    def message_type(self) -> Literal["pulling_agent_error_message"]:
        return "pulling_agent_error_message"

    @classmethod
    def from_exception(cls, error: BaseException) -> PullingAgentErrorMessage:
        return cls(error=ErrorDetails.from_exception(error))


class AgentStateMappingErrorMessage(BaseMessage):
    """Records a failure to apply a message to an agent state."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    exception: Exception
    previous_state: BaseModel
    message: BaseMessage

    @property
    def message_type(self) -> Literal["agent_state_mapping_error_message"]:
        return "agent_state_mapping_error_message"


type Message = BaseMessage


def _message_tag(message_type: type[BaseMessage]) -> str:
    return literal_property_tag(message_type, "message_type")


def create_message_adapter() -> TypeAdapter[BaseMessage]:
    """Build an adapter from every concrete message subclass imported so far."""
    return create_dynamic_adapter(BaseMessage, "message_type", _message_tag)

__all__ = [
    "AgentRunCompletedMessage",
    "AgentRunErrorMessage",
    "AgentStateMappingErrorMessage",
    "ErrorDetails",
    "GeneralErrorMessage",
    "ListenerErrorMessage",
    "PullingAgentErrorMessage",
    "TurnErrorMessage",
    "Message",
    "create_message_adapter",
    "ModelRequestMessage",
    "ModelResponseMessage",
    "UserMessage",
]
