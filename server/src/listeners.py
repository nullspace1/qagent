"""Message listener contracts."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pydantic import BaseModel, TypeAdapter, computed_field

from .messages_base import BaseMessage
from .polymorphic_adapter import create_dynamic_adapter, literal_property_tag



class BaseEventListener(BaseModel, ABC):
    """Base class for objects that react to newly pushed messages."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    @abstractmethod
    def listener_type(self) -> str:
        """Return the stable listener discriminator."""
        raise NotImplementedError

    @abstractmethod
    def on_message(
        self, last_message: BaseMessage, message_history: Sequence[BaseMessage]
    ) -> BaseMessage:
        """Return the message produced in response to ``last_message``."""
        raise NotImplementedError


type EventListener = BaseEventListener


def _listener_tag(listener_type: type[BaseEventListener]) -> str:
    return literal_property_tag(listener_type, "listener_type")


def create_listener_adapter() -> TypeAdapter[BaseEventListener]:
    """Build an adapter from every concrete listener imported so far."""
    return create_dynamic_adapter(
        BaseEventListener,
        "listener_type",
        _listener_tag,
    )
