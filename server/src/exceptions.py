"""Domain-specific exceptions raised by conversation operations."""


class ListenerException(Exception):
    """Raised when an event listener cannot process a message."""


class AgentStateMappingException(Exception):
    """Raised when a message cannot be applied to the agent state."""
